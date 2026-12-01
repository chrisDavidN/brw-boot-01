# Car spec-sheet poster generator

Maakt automatisch minimalistische auto-posters in "spec sheet"-stijl uit een foto + JSON-config.

```
pip install -r requirements.txt
python make_poster.py configs/volvo_ex60.json            # A3 @ 300 dpi
python make_poster.py configs/volvo_ex60.json --draft    # snelle layoutcheck (100 dpi, geen ESRGAN)
python make_poster.py configs/*.json --size 50x70 --bleed 3
python make_poster.py a.json b.json --duo "DUO 01"       # 4:5 social mockup, twee lijsten naast elkaar
```

Modellen (BiRefNet ~180 MB, Real-ESRGAN ~65 MB) en fonts (Montserrat, Archivo Black)
worden bij de eerste run automatisch gedownload. Uitsnedes en upscales worden gecachet in `cache/`.

## Config

```jsonc
{
  "brand": "VOLVO", "model": "EX60", "suffix": "P12", "subtitle": "HEICO SPORTIV",
  "accent_color": "auto",          // of "#C8102E"
  "year": 2026,
  "specs_left":  [["Battery","117 kWh"],["Power","680 HP"],["Torque","790 NM"],["Weight","2305 KG"]],
  "specs_right": [["0-100 km/h","3.9 S"],["Top speed","180 KM/H"]],
  "flag": "SE",                    // AT BE CH DE DK FI FR GB IT JP NL NO SE US
  "image": "input/volvo.jpg",
  "size": "A3",                    // A5 A4 A3 A2 A1, 30x40 40x50 50x70 70x100 (cm), 300x400mm
  // optioneel
  "mirror": false,                 // auto spiegelen
  "car_width": 0.85,               // fractie van posterbreedte
  "shadow": {"ambient_opacity": 0.2, "occlusion_opacity": 0.55, "contact_opacity": 0.9}
}
```
`//`-commentaar in de JSON is toegestaan.

## Pipeline

| Stap | Module | Wat |
|---|---|---|
| 1 | `poster/cutout.py` | BiRefNet (`birefnet-general`, fallback `isnet-general-use`) → trimap → closed-form alpha matting → vloer/schaduw eruit (geometrisch: grondlijn door de bandcontactpunten, dunne vloerstroken, model-masker i.p.v. matting op alle naar beneden gerichte randen) → grootste object → kleur-decontaminatie (multi-level foreground estimation, geen halo) → strakke crop |
| 2 | `poster/upscale.py` | Doelbreedte = 85% van posterbreedte. Factor ≤ 1,3: Lanczos. ≤ 2,6: Real-ESRGAN x2 (+ rest ≤ 1,3 Lanczos). Daarboven: x4. Eigen RRDBNet-implementatie met officiële gewichten (geen `basicsr`), tiled, CPU of CUDA; optioneel ONNX (`python -m poster.upscale --export`) |
| 3 | `poster/shadow.py` | Grondmodel per kolom: raaklijn onder twee banden (perspectief/schuine grondlijn in 3/4-aanzicht), onder overhangen het onderste convex omhulsel minus bodemvrijheid. Drie lagen uit het masker: contact (blur ~6 px, 90%), occlusie (silhouet → 8% hoogte, blur ~32 px, 55%, donkerder in het midden), ambient (110% breed, blur ~125 px, 20%). Warme donkergrijze schaduwkleur. Blur schaalt mee met het formaat (waardes gelden voor A3/300 dpi) |
| 4 | `poster/render.py` | Alles relatief aan posterbreedte. Accentkleur via k-means in CIELAB op lakpixels (zonder banden/ruiten/highlights); grijze/zwarte/witte auto's → bijna zwart; contrast ≥ 3:1 gegarandeerd. Te lange modelnamen en botsende spec-kolommen krimpen automatisch |
| 5 | `poster/output.py` | PNG (300 dpi-tag), PDF op exact fysiek formaat, JPG-preview, optioneel framed mockup / duo-mockup (1080×1350) |

## Bekende beperkingen

- **Frontaal of zuiver achteraanzicht**: dan zijn er geen twee banden om een grondlijn door te trekken; de tool valt terug op een vlakke grondlijn op het laagste punt.
- **Auto afgesneden in de bron**: geeft een waarschuwing; het resultaat is dan onbruikbaar.
- **Kleine bronnen** (> x4 nodig): Real-ESRGAN x4 + Lanczos, met een waarschuwing. Kentekens en kleine letters kunnen er "geschilderd" uitzien.
- **Glas**: BiRefNet maakt ramen dekkend (gewenst bij donkere ruiten); de oude achtergrond door glas heen blijft zichtbaar.
- **CPU-tijd** (4 cores): A3 ≈ 75 s (x2), 50×70 ≈ 3 min (x4), piek ~3,7 GB RAM. Draai niet meerdere renders parallel: BiRefNet gebruikt meerdere GB.
