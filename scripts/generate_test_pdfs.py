from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "DejaVuSansMono.ttf",
        "LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:/Windows/Fonts/consola.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_text_to_pdf(lines: list[str], output_path: Path) -> None:
    width, height = 1240, 1754  # A4 at 150 DPI
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    title_font = _load_font(28)
    body_font = _load_font(20)

    y = 70
    for idx, line in enumerate(lines):
        font = title_font if idx == 0 else body_font
        draw.text((70, y), line, fill="black", font=font)
        y += 42 if idx == 0 else 30

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, "PDF", resolution=150.0)


def main() -> None:
    out_dir = Path("data/samples")

    # Planted discrepancy 1: 14200 + 850 + 150 = 15200, printed total is 15800.00 (+600)
    # Planted discrepancy 3: EU origin claimed (Italy) with no EUR.1 certificate in dossier
    invoice_lines = [
        "COMMERCIAL INVOICE",
        "---------------------------------------------------------------------",
        "Invoice No: INV-2026-0842             Date: 2026-11-18",
        "Exporter:   MECCANICA MILANO S.R.L., Via Torino 45, Milan, ITALY",
        "Importer:   STE TUNISIENNE INDUSTRIE SARL, ZI Ben Arous, TUNISIA",
        "Importer MF: 1234567/A/M/000",
        "Incoterms:  CIF RADES (Incoterms 2020)      Currency: EUR",
        "Country of Origin: ITALY (European Union)",
        "",
        "Line | HS Code    | Description               | Qty | Unit EUR | Total EUR",
        "-----+------------+---------------------------+-----+----------+----------",
        "1    | 8413.70.21 | Centrifugal Water Pumps   | 10  | 1250.00  | 12500.00",
        "2    | 8481.80.99 | Industrial Brass Valves   | 20  |   85.00  |  1700.00",
        "",
        "Subtotal:   14200.00 EUR",
        "Freight:      850.00 EUR",
        "Insurance:    150.00 EUR",
        "TOTAL CIF:  15800.00 EUR",
        "",
        "Payment Terms: 60 Days Wire Transfer",
    ]

    packing_lines = [
        "PACKING LIST",
        "---------------------------------------------------------------------",
        "Packing List No: PL-2026-0842         Date: 2026-11-18",
        "Ref Invoice:     INV-2026-0842",
        "Shipper:         MECCANICA MILANO S.R.L., Milan, ITALY",
        "Consignee:       STE TUNISIENNE INDUSTRIE SARL, Ben Arous, TUNISIA",
        "",
        "Item | Description               | Packages | Net Wt (kg) | Gross Wt (kg)",
        "-----+---------------------------+----------+-------------+--------------",
        "1    | Centrifugal Water Pumps   | 10 Crates| 1100.0      | 1250.0",
        "2    | Industrial Brass Valves   |  2 Pallets|  140.0      |  170.0",
        "",
        "Total Packages:     12",
        "Total Net Weight:   1240.0 kg",
        "Total Gross Weight: 1420.0 kg",
        "Container No:       MSCU4829104",
    ]

    # Planted discrepancy 2: Gross weight 1580.0 KG vs 1420.0 kg on Packing List (+160 kg)
    bl_lines = [
        "BILL OF LADING (OCEAN)",
        "---------------------------------------------------------------------",
        "B/L Number:         MSCU-TN-994821    Date of Issue: 2026-11-20",
        "Shipper:            MECCANICA MILANO S.R.L., Milan, ITALY",
        "Consignee:          STE TUNISIENNE INDUSTRIE SARL, Ben Arous, TUNISIA",
        "Port of Loading:    GENOA, ITALY",
        "Port of Discharge:  RADES, TUNISIA",
        "Vessel / Voyage:    MSC MEDITERRANEA / V.204W",
        "Container No:       MSCU4829104       Seal No: SL993821",
        "Freight Terms:      FREIGHT PREPAID",
        "",
        "Packages:           12 PACKAGES (10 CRATES + 2 PALLETS)",
        "Description:        CENTRIFUGAL WATER PUMPS AND BRASS VALVES",
        "Gross Weight:       1580.0 KG",
    ]

    render_text_to_pdf(invoice_lines, out_dir / "invoice_01.pdf")
    render_text_to_pdf(packing_lines, out_dir / "packing_list_01.pdf")
    render_text_to_pdf(bl_lines, out_dir / "bl_01.pdf")
    print(f"Generated 3 test PDFs in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
