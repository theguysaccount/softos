"""Zero-dependency pure-Python ISO/IEC 18004 QR code encoder (SVG + terminal ASCII).

Implements Byte-mode QR encoding for Versions 1-14 (Error Correction Level M, up to
363 UTF-8 bytes) with genuine GF(256) Reed-Solomon error correction, alignment
patterns, BCH format/version codes, and 8-mask penalty optimization.
"""

from __future__ import annotations

from html import escape

# ISO/IEC 18004 Table 9 — Level M block structure for Versions 1..14:
# version -> (ec_codewords_per_block, [(num_blocks, data_codewords_per_block), ...])
_EC_M_TABLE: dict[int, tuple[int, list[tuple[int, int]]]] = {
    1: (10, [(1, 16)]),
    2: (16, [(1, 28)]),
    3: (26, [(1, 44)]),
    4: (18, [(2, 32)]),
    5: (24, [(2, 43)]),
    6: (16, [(4, 27)]),
    7: (18, [(4, 31)]),
    8: (22, [(2, 38), (2, 39)]),
    9: (22, [(3, 36), (2, 37)]),
    10: (26, [(4, 43), (1, 44)]),
    11: (30, [(1, 50), (4, 51)]),
    12: (22, [(6, 36), (2, 37)]),
    13: (22, [(8, 37), (1, 38)]),
    14: (24, [(4, 40), (5, 41)]),
}

# ISO/IEC 18004 Table E.1 — Alignment pattern center coordinates for Versions 1..14
_ALIGNMENT_CENTERS: dict[int, list[int]] = {
    1: [],
    2: [6, 18],
    3: [6, 22],
    4: [6, 26],
    5: [6, 30],
    6: [6, 34],
    7: [6, 22, 38],
    8: [6, 24, 42],
    9: [6, 26, 46],
    10: [6, 28, 50],
    11: [6, 30, 54],
    12: [6, 32, 58],
    13: [6, 34, 62],
    14: [6, 26, 46, 66],
}


def _gf_mul(a: int, b: int) -> int:
    """Multiply two bytes in GF(2^8) modulo x^8 + x^4 + x^3 + x^2 + 1 (0x11d)."""
    res = 0
    for _ in range(8):
        if b & 1:
            res ^= a
        carry = a & 0x80
        a = (a << 1) & 0xFF
        if carry:
            a ^= 0x1D
        b >>= 1
    return res


def _rs_generator_poly(degree: int) -> list[int]:
    """Compute Reed-Solomon generator polynomial coefficients (excluding leading x^degree=1)."""
    poly = [1]
    root = 1
    for _ in range(degree):
        # Multiply poly by (x + root)
        nxt = [0] * (len(poly) + 1)
        for i, coeff in enumerate(poly):
            nxt[i] ^= coeff
            nxt[i + 1] ^= _gf_mul(coeff, root)
        poly = nxt
        root = _gf_mul(root, 2)
    return poly[1:]  # drop leading 1


def _rs_remainder(data: list[int], ec_len: int) -> list[int]:
    gen = _rs_generator_poly(ec_len)
    rem = [0] * ec_len
    for b in data:
        factor = b ^ rem[0]
        rem = rem[1:] + [0]
        if factor:
            for i in range(ec_len):
                rem[i] ^= _gf_mul(gen[i], factor)
    return rem


def _select_version(payload_len: int) -> int:
    for version in range(1, 15):
        _, groups = _EC_M_TABLE[version]
        total_data_cw = sum(n * k for n, k in groups)
        count_bits = 8 if version <= 9 else 16
        # 4-bit mode indicator + count_bits + 8 * payload_len must fit in total_data_cw * 8
        if 4 + count_bits + payload_len * 8 <= total_data_cw * 8:
            return version
    raise ValueError(f"QR payload too long ({payload_len} bytes; max 363 bytes supported).")


def _encode_data_codewords(payload: bytes, version: int) -> list[int]:
    _, groups = _EC_M_TABLE[version]
    total_data_cw = sum(n * k for n, k in groups)
    total_bits = total_data_cw * 8

    bits: list[int] = []

    def _append_bits(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    # Byte mode indicator: 0100
    _append_bits(0b0100, 4)
    count_bits = 8 if version <= 9 else 16
    _append_bits(len(payload), count_bits)
    for b in payload:
        _append_bits(b, 8)

    # Terminator (up to 4 zero bits)
    term_len = min(4, total_bits - len(bits))
    bits.extend([0] * term_len)
    # Pad to byte boundary
    while len(bits) % 8 != 0:
        bits.append(0)

    codewords: list[int] = []
    for i in range(0, len(bits), 8):
        val = 0
        for j in range(8):
            val = (val << 1) | bits[i + j]
        codewords.append(val)

    # Alternate pad bytes 0xEC and 0x11
    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(codewords) < total_data_cw:
        codewords.append(pad_bytes[pad_idx])
        pad_idx ^= 1

    return codewords


def _interleave_blocks(data_cw: list[int], version: int) -> list[int]:
    ec_len, groups = _EC_M_TABLE[version]
    data_blocks: list[list[int]] = []
    ec_blocks: list[list[int]] = []

    offset = 0
    for num_blocks, block_data_len in groups:
        for _ in range(num_blocks):
            block = data_cw[offset : offset + block_data_len]
            offset += block_data_len
            data_blocks.append(block)
            ec_blocks.append(_rs_remainder(block, ec_len))

    result: list[int] = []
    max_data_len = max(len(b) for b in data_blocks)
    for i in range(max_data_len):
        for block in data_blocks:
            if i < len(block):
                result.append(block[i])
    for i in range(ec_len):
        for ec in ec_blocks:
            result.append(ec[i])
    return result


def _format_bits(mask: int) -> int:
    # Level M = 0b00, combined with 3-bit mask (0..7)
    data = (0b00 << 3) | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    bits = ((data << 10) | rem) ^ 0x5412
    return bits


def _version_bits(version: int) -> int:
    rem = version
    for _ in range(12):
        rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
    return (version << 12) | rem


def _build_base_matrix(version: int) -> tuple[list[list[int]], list[list[bool]]]:
    size = version * 4 + 17
    modules = [[0] * size for _ in range(size)]
    is_func = [[False] * size for _ in range(size)]

    def _set_func(r: int, c: int, val: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            modules[r][c] = val
            is_func[r][c] = True

    # Timing patterns (row 6 and col 6)
    for i in range(size):
        bit = 1 if i % 2 == 0 else 0
        _set_func(6, i, bit)
        _set_func(i, 6, bit)

    # Finder patterns + 1-module white separator
    for fr, fc in ((3, 3), (3, size - 4), (size - 4, 3)):
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                r, c = fr + dr, fc + dc
                if 0 <= r < size and 0 <= c < size:
                    dist = max(abs(dr), abs(dc))
                    val = 1 if (dist != 2 and dist != 4) else 0
                    _set_func(r, c, val)

    # Alignment patterns
    centers = _ALIGNMENT_CENTERS[version]
    for i, r0 in enumerate(centers):
        for j, c0 in enumerate(centers):
            if (i == 0 and j == 0) or (i == 0 and j == len(centers) - 1) or (i == len(centers) - 1 and j == 0):
                continue
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    dist = max(abs(dr), abs(dc))
                    _set_func(r0 + dr, c0 + dc, 1 if dist != 1 else 0)

    # Reserve format info modules (written with actual mask later) + dark module
    for i in range(9):
        if i != 6:
            _set_func(8, i, 0)
            _set_func(i, 8, 0)
    for i in range(8):
        _set_func(8, size - 1 - i, 0)
    for i in range(7):
        _set_func(size - 1 - i, 8, 0)
    _set_func(size - 8, 8, 1)  # fixed dark module

    # Version information blocks for Version >= 7
    if version >= 7:
        vbits = _version_bits(version)
        for i in range(18):
            bit = (vbits >> i) & 1
            a = size - 11 + (i % 3)
            b = i // 3
            _set_func(a, b, bit)
            _set_func(b, a, bit)

    return modules, is_func


def _place_codewords(modules: list[list[int]], is_func: list[list[bool]], codewords: list[int]) -> None:
    size = len(modules)
    bit_stream: list[int] = []
    for cw in codewords:
        for shift in range(7, -1, -1):
            bit_stream.append((cw >> shift) & 1)

    idx = 0
    total_bits = len(bit_stream)
    upward = True
    col = size - 1
    while col >= 1:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if upward else range(size)
        for row in rows:
            for dc in (0, -1):
                c = col + dc
                if not is_func[row][c]:
                    modules[row][c] = bit_stream[idx] if idx < total_bits else 0
                    idx += 1
        col -= 2
        upward = not upward


def _mask_condition(mask: int, r: int, c: int) -> bool:
    if mask == 0:
        return (r + c) % 2 == 0
    if mask == 1:
        return r % 2 == 0
    if mask == 2:
        return c % 3 == 0
    if mask == 3:
        return (r + c) % 3 == 0
    if mask == 4:
        return (r // 2 + c // 3) % 2 == 0
    if mask == 5:
        return (r * c) % 2 + (r * c) % 3 == 0
    if mask == 6:
        return ((r * c) % 2 + (r * c) % 3) % 2 == 0
    return ((r + c) % 2 + (r * c) % 3) % 2 == 0


def _write_format_info(modules: list[list[int]], mask: int) -> None:
    size = len(modules)
    bits = _format_bits(mask)

    # Copy 1 around top-left finder
    for i in range(6):
        modules[i][8] = (bits >> i) & 1
    modules[7][8] = (bits >> 6) & 1
    modules[8][8] = (bits >> 7) & 1
    modules[8][7] = (bits >> 8) & 1
    for i in range(9, 15):
        modules[8][14 - i] = (bits >> i) & 1

    # Copy 2 around top-right and bottom-left finders
    for i in range(8):
        modules[8][size - 1 - i] = (bits >> i) & 1
    for i in range(8, 15):
        modules[size - 15 + i][8] = (bits >> i) & 1
    modules[size - 8][8] = 1


def _penalty_score(modules: list[list[int]]) -> int:
    size = len(modules)
    penalty = 0

    # Rule 1: 5+ consecutive same-color modules in row or col
    for r in range(size):
        run_color = modules[r][0]
        run_len = 1
        for c in range(1, size):
            if modules[r][c] == run_color:
                run_len += 1
            else:
                if run_len >= 5:
                    penalty += 3 + (run_len - 5)
                run_color = modules[r][c]
                run_len = 1
        if run_len >= 5:
            penalty += 3 + (run_len - 5)

    for c in range(size):
        run_color = modules[0][c]
        run_len = 1
        for r in range(1, size):
            if modules[r][c] == run_color:
                run_len += 1
            else:
                if run_len >= 5:
                    penalty += 3 + (run_len - 5)
                run_color = modules[r][c]
                run_len = 1
        if run_len >= 5:
            penalty += 3 + (run_len - 5)

    # Rule 2: 2x2 same-color blocks
    for r in range(size - 1):
        row0 = modules[r]
        row1 = modules[r + 1]
        for c in range(size - 1):
            v = row0[c]
            if v == row0[c + 1] == row1[c] == row1[c + 1]:
                penalty += 3

    # Rule 3: Finder-like 1:1:3:1:1 patterns with 4 light modules on either side
    pat1 = (1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0)
    pat2 = (0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1)
    for r in range(size):
        row = modules[r]
        for c in range(size - 10):
            seg = tuple(row[c : c + 11])
            if seg == pat1 or seg == pat2:
                penalty += 40
    for c in range(size):
        col_vals = [modules[r][c] for r in range(size)]
        for r in range(size - 10):
            seg = tuple(col_vals[r : r + 11])
            if seg == pat1 or seg == pat2:
                penalty += 40

    # Rule 4: Dark/light balance deviation from 50%
    dark = sum(sum(row) for row in modules)
    total = size * size
    k = abs(dark * 20 - total * 10) // total
    penalty += k * 10

    return penalty


def encode_qr_matrix(text: str) -> list[list[int]]:
    """Encode a UTF-8 string into an ISO/IEC 18004 QR code module matrix (1=dark, 0=light)."""
    payload = text.encode("utf-8")
    version = _select_version(len(payload))
    data_cw = _encode_data_codewords(payload, version)
    full_cw = _interleave_blocks(data_cw, version)

    base_modules, is_func = _build_base_matrix(version)
    _place_codewords(base_modules, is_func, full_cw)

    size = len(base_modules)
    best_matrix: list[list[int]] | None = None
    best_penalty = 1 << 30

    for mask in range(8):
        cand = [row[:] for row in base_modules]
        for r in range(size):
            for c in range(size):
                if not is_func[r][c] and _mask_condition(mask, r, c):
                    cand[r][c] ^= 1
        _write_format_info(cand, mask)
        score = _penalty_score(cand)
        if score < best_penalty:
            best_penalty = score
            best_matrix = cand

    assert best_matrix is not None
    return best_matrix


def render_qr_svg(
    text: str,
    *,
    border: int = 4,
    scale: int = 8,
    fg: str = "#0B0C10",
    bg: str = "#FFFFFF",
) -> str:
    """Render a crisp, scannable standalone SVG QR code for `text`."""
    matrix = encode_qr_matrix(text)
    size = len(matrix)
    dim = size + border * 2
    px = dim * scale

    path_parts: list[str] = []
    for r, row in enumerate(matrix):
        y = r + border
        c = 0
        while c < size:
            if row[c]:
                start = c
                while c < size and row[c]:
                    c += 1
                width = c - start
                path_parts.append(f"M{start + border} {y}h{width}v1h-{width}z")
            else:
                c += 1

    path_d = "".join(path_parts)
    safe_label = escape(f"QR code for {text[:120]}")
    return (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {dim} {dim}" '
        f'width="{px}" height="{px}" role="img" aria-label="{safe_label}" '
        f'shape-rendering="crispEdges">\n'
        f'  <rect width="100%" height="100%" fill="{escape(bg)}"/>\n'
        f'  <path d="{path_d}" fill="{escape(fg)}"/>\n'
        f'</svg>\n'
    )


def render_qr_ascii(text: str, *, border: int = 2, invert: bool = False) -> str:
    """Render a compact, scannable terminal QR code using Unicode half-block characters."""
    matrix = encode_qr_matrix(text)
    size = len(matrix)
    padded_size = size + border * 2
    grid = [[0] * padded_size for _ in range(padded_size)]
    for r in range(size):
        for c in range(size):
            grid[r + border][c + border] = matrix[r][c]

    if invert:
        grid = [[1 - v for v in row] for row in grid]

    # Use upper/lower half blocks so 2 QR rows fit in 1 terminal line (proper 1:1 aspect ratio)
    # On dark terminals: white background (light module = filled block) vs dark module = space
    # Standard scannable light-on-dark rendering: light module (0) = white block, dark module (1) = empty
    lines: list[str] = []
    for r in range(0, padded_size, 2):
        top = grid[r]
        bot = grid[r + 1] if r + 1 < padded_size else [1 if invert else 0] * padded_size
        chars: list[str] = []
        for t, b in zip(top, bot):
            # Light = 0 -> white cell, Dark = 1 -> black cell
            # When invert=False (dark terminal), draw light modules with white block glyphs so cameras read dark modules on white quiet zone.
            t_white = (t == 0)
            b_white = (b == 0)
            if t_white and b_white:
                chars.append("█")
            elif t_white and not b_white:
                chars.append("▀")
            elif not t_white and b_white:
                chars.append("▄")
            else:
                chars.append(" ")
        lines.append("".join(chars))
    return "\n".join(lines)
