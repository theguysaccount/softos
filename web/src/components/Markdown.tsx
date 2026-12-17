import React, { useState } from "react";
import { Check, Copy } from "lucide-react";

interface MarkdownProps {
  content: string;
  className?: string;
}

type Block =
  | { type: "code"; lang: string; code: string }
  | { type: "heading"; level: number; text: string }
  | { type: "ul"; items: string[] }
  | { type: "ol"; items: string[] }
  | { type: "blockquote"; lines: string[] }
  | { type: "hr" }
  | { type: "table"; headers: string[]; rows: string[][] }
  | { type: "paragraph"; text: string };

function sanitizeHref(raw: string): string | null {
  const trimmed = raw.trim();
  if (/^(https?:|mailto:|\/|#)/i.test(trimmed)) return trimmed;
  return null;
}

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Matches: `inline code`, [label](url), **bold**, boundary-checked __bold__, ~~strike~~, *italic*, boundary-checked _italic_
  // Underscore emphasis requires word/path boundaries so snake_case identifiers (@local_echo/echo_signal, morel/__init__.py) stay verbatim.
  const pattern =
    /(`[^`\n]+`|\[[^\]]+\]\([^)\s]+\)|\*\*[^*\n]+\*\*|(?<![A-Za-z0-9_/])__(?!\s)[^_\n]*?(?<!\s)__(?![A-Za-z0-9_/]|\.[A-Za-z])|~~[^~\n]+~~|\*(?!\s)[^*\n]*?(?<!\s)\*|(?<![A-Za-z0-9_/])_(?!\s)[^_\n]*?(?<!\s)_(?![A-Za-z0-9_/]|\.[A-Za-z]))/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code
          key={key++}
          className="break-words [overflow-wrap:anywhere] rounded-[2px] border border-zinc-800 bg-[#050505] px-1.5 py-0.5 font-mono text-[12px] text-[#45F3FF]"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("[")) {
      const m = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(token);
      const href = m ? sanitizeHref(m[2]) : null;
      if (m && href) {
        nodes.push(
          <a
            key={key++}
            href={href}
            target={href.startsWith("http") ? "_blank" : undefined}
            rel={href.startsWith("http") ? "noopener noreferrer" : undefined}
            className="text-[#45F3FF] underline decoration-[#45F3FF]/40 underline-offset-2 transition hover:text-cyan-200 hover:decoration-[#45F3FF]"
          >
            {m[1]}
          </a>
        );
      } else {
        nodes.push(token);
      }
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      nodes.push(
        <strong key={key++} className="font-semibold text-zinc-50">
          {renderInline(token.slice(2, -2))}
        </strong>
      );
    } else if (token.startsWith("~~") && token.endsWith("~~")) {
      nodes.push(
        <del key={key++} className="text-zinc-500 line-through">
          {renderInline(token.slice(2, -2))}
        </del>
      );
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      nodes.push(
        <em key={key++} className="italic text-zinc-200">
          {renderInline(token.slice(1, -1))}
        </em>
      );
    } else {
      nodes.push(token);
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function parseTableRow(line: string): string[] {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function parseBlocks(markdown: string): Block[] {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  const blocks: Block[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Fenced code block (```lang ... ```) — also tolerates unclosed streaming fences
    const fence = /^```([a-zA-Z0-9_+-]*)\s*$/.exec(line.trim());
    if (fence) {
      const lang = fence[1] || "text";
      const codeLines: string[] = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length && /^```\s*$/.test(lines[i].trim())) {
        i++;
      }
      blocks.push({ type: "code", lang, code: codeLines.join("\n") });
      continue;
    }

    // Horizontal rule
    if (/^(\s*[-*_]\s*){3,}$/.test(line)) {
      blocks.push({ type: "hr" });
      i++;
      continue;
    }

    // Heading (# through ####)
    const heading = /^(#{1,4})\s+(.+)$/.exec(line.trim());
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, text: heading[2].trim() });
      i++;
      continue;
    }

    // Pipe Table
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const headers = parseTableRow(line);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
        rows.push(parseTableRow(lines[i]));
        i++;
      }
      blocks.push({ type: "table", headers, rows });
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ""));
        i++;
      }
      blocks.push({ type: "blockquote", lines: quoteLines });
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ""));
        i++;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    // Ordered list
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+[.)]\s+/, ""));
        i++;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    // Paragraph (coalesce contiguous plain lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```/.test(lines[i].trim()) &&
      !/^(#{1,4})\s+/.test(lines[i].trim()) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^(\s*[-*_]\s*){3,}$/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    blocks.push({ type: "paragraph", text: paraLines.join("\n") });
  }

  return blocks;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  function handleCopy() {
    navigator.clipboard.writeText(code).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="my-2.5 overflow-hidden rounded-[2px] border border-zinc-800 bg-[#050505]">
      <div className="flex items-center justify-between border-b border-zinc-800 bg-[#0B0C10] px-3 py-1.5">
        <span className="font-mono text-[10px] uppercase tracking-wider text-zinc-500">{lang}</span>
        <button
          type="button"
          onClick={handleCopy}
          className={`flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider transition ${
            copied ? "text-emerald-400" : "text-zinc-400 hover:text-[#45F3FF]"
          }`}
        >
          {copied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-[12px] leading-relaxed text-zinc-200">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function Markdown({ content, className = "" }: MarkdownProps) {
  const blocks = parseBlocks(content || "");

  return (
    <div className={`space-y-2.5 text-sm leading-relaxed text-zinc-100 ${className}`}>
      {blocks.map((block, idx) => {
        if (block.type === "code") {
          return <CodeBlock key={idx} lang={block.lang} code={block.code} />;
        }
        if (block.type === "heading") {
          const styles = [
            "font-display text-lg font-semibold text-zinc-50 pt-1",
            "font-display text-base font-semibold text-zinc-50 pt-1",
            "font-display text-sm font-semibold text-zinc-100 pt-0.5",
            "font-mono text-xs font-semibold uppercase tracking-wider text-[#45F3FF] pt-0.5",
          ];
          return (
            <div key={idx} className={styles[Math.min(block.level - 1, 3)]}>
              {renderInline(block.text)}
            </div>
          );
        }
        if (block.type === "hr") {
          return <hr key={idx} className="my-2 border-zinc-800" />;
        }
        if (block.type === "blockquote") {
          return (
            <blockquote
              key={idx}
              className="break-words [overflow-wrap:anywhere] border-l-2 border-[#45F3FF]/60 bg-[#050505]/70 px-3 py-1.5 text-xs text-zinc-300"
            >
              {block.lines.map((l, li) => (
                <div key={li}>{renderInline(l)}</div>
              ))}
            </blockquote>
          );
        }
        if (block.type === "ul") {
          return (
            <ul key={idx} className="space-y-1 pl-4 text-sm text-zinc-200">
              {block.items.map((item, ii) => (
                <li
                  key={ii}
                  className="list-disc break-words [overflow-wrap:anywhere] marker:text-[#45F3FF]/70"
                >
                  {renderInline(item)}
                </li>
              ))}
            </ul>
          );
        }
        if (block.type === "ol") {
          return (
            <ol key={idx} className="space-y-1 pl-5 text-sm text-zinc-200">
              {block.items.map((item, ii) => (
                <li
                  key={ii}
                  className="list-decimal break-words [overflow-wrap:anywhere] marker:font-mono marker:text-xs marker:text-zinc-500"
                >
                  {renderInline(item)}
                </li>
              ))}
            </ol>
          );
        }
        if (block.type === "table") {
          return (
            <div key={idx} className="my-2 overflow-x-auto rounded-[2px] border border-zinc-800 bg-[#050505]">
              <table className="w-full text-left font-mono text-xs">
                <thead className="border-b border-zinc-800 bg-[#0B0C10] text-[10px] uppercase text-zinc-400">
                  <tr>
                    {block.headers.map((h, hi) => (
                      <th key={hi} className="px-3 py-1.5 font-medium">
                        {renderInline(h)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-800/70">
                  {block.rows.map((row, ri) => (
                    <tr key={ri}>
                      {row.map((cell, ci) => (
                        <td key={ci} className="px-3 py-1.5 text-zinc-300">
                          {renderInline(cell)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }
        return (
          <p
            key={idx}
            className="whitespace-pre-wrap break-words [overflow-wrap:anywhere] text-sm leading-relaxed text-zinc-200"
          >
            {renderInline(block.text)}
          </p>
        );
      })}
    </div>
  );
}
