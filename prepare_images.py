from pathlib import Path
from PIL import Image

GIRIS = Path("ham-fotograflar")
CIKIS = Path("data/original")
BOYUT = 512

CIKIS.mkdir(parents=True, exist_ok=True)

for dosya in sorted(GIRIS.iterdir()):
    if dosya.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue
    img = Image.open(dosya).convert("RGB")
    w, h = img.size

    # Kare değilse ortadan kırp
    if w != h:
        k = min(w, h)
        sol, ust = (w - k) // 2, (h - k) // 2
        img = img.crop((sol, ust, sol + k, ust + k))

    img = img.resize((BOYUT, BOYUT), Image.LANCZOS)
    img.save(CIKIS / f"{dosya.stem}.png")
    print(f"{dosya.name} -> {BOYUT}x{BOYUT}")