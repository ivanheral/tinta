#!/usr/bin/env python3
"""Generate tests/fixtures/outlined.pdf — a 2-page PDF with a nested outline.

Hand-built (no deps): correct xref offsets, outline objects with /Dest
arrays pointing at page objects, one nested child item.
"""
import pathlib

S1 = b"BT /F1 24 Tf 72 720 Td (Chapter One) Tj ET"
S2 = b"BT /F1 24 Tf 72 720 Td (Chapter Two) Tj ET"


def stream(content: bytes) -> bytes:
    return b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content)


objs = {
    1: b"<< /Type /Catalog /Pages 2 0 R /Outlines 5 0 R >>",
    2: b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
    3: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >> /Contents 6 0 R >>",
    4: b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 7 0 R >> >> /Contents 8 0 R >>",
    5: b"<< /Type /Outlines /Count 3 /First 9 0 R /Last 10 0 R >>",
    6: stream(S1),
    7: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    8: stream(S2),
    9: b"<< /Title (Chapter One) /Parent 5 0 R /Dest [3 0 R /Fit] /First 11 0 R /Count 1 /Next 10 0 R >>",
    10: b"<< /Title (Chapter Two) /Parent 5 0 R /Dest [4 0 R /Fit] /Prev 9 0 R >>",
    11: b"<< /Title (Section 1.1) /Parent 9 0 R /Dest [3 0 R /Fit] >>",
}

out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
offsets = {}
for i in range(1, 12):
    offsets[i] = len(out)
    out += b"%d 0 obj\n" % i + objs[i] + b"\nendobj\n"
xref = len(out)
out += b"xref\n0 12\n0000000000 65535 f \n"
for i in range(1, 12):
    out += b"%010d 00000 n \n" % offsets[i]
out += b"trailer\n<< /Size 12 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref

dest = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "outlined.pdf"
dest.write_bytes(bytes(out))
print(f"wrote {dest} ({len(out)} bytes)")