# Devir notu — sıradaki adımlar

## Şu anki durum (v0.8.0)

- `gr_physics.py`: CUDA gerektirmeyen referans fizik (jeodezik, ışık yol süresi, Novikov–Thorne akısı, g-faktörü, türbülans deseni, limb darkening, kara cisim → sRGB, bloom, gökyüzü dokusu) ve tabloların satır düzeni (`RayGrid`).
- `gr_raytracer.py`: CUDA çekirdekleri, `Renderer`, CLI, etkileşimli görüntüleyici.
- Doğrulama (RTX 5060 Laptop, Python 3.13):
  - `py -3.13 -m unittest test_physics` → 44 CPU testi (GitHub Actions'ta da çalışır)
  - `py -3.13 -m unittest test_gpu` → 23 GPU testi
  - `py -3.13 gr_raytracer.py --validate` → 10 kontrol

## Çalışma kuralı (bozma)

Yeni fizik önce `gr_physics.py` içinde Python olarak yazılır ve test edilir, GPU'ya **tablo (LUT)** olarak yüklenir, ardından `test_gpu.py` içinde CPU tahmini ile piksel eşlik testi eklenir. Formülü CUDA içinde elle çoğaltma. Zorunlu istisnalar (`RayGrid.position`, `disk_turbulence`, `apply_bloom`) çekirdekte "Mirrors ..." veya "reference" notuyla işaretli ve eşlik testiyle korunuyor.

Kare parametreleri tek yerde, `SCENE_CUDA` içindeki C yapısında tanımlı; NumPy karşılığı `struct_dtype` ile ondan türetiliyor. Yeni parametre için yapıya alan ekleyip `_set_scene` çağrısında doldurmak yeterli.

## Süre ölçerken

Dizüstü GPU'sunun saati 180 MHz ile 3090 MHz arasında değişiyor; aynı kare 1 ms de 3 ms de sürebiliyor. Arka plandaki CPU yükü de görüntüleyicinin FPS'ini birkaç kat oynatıyor. İki sürümü ayrı ayrı değil, ısınmadan sonra aynı süreçte dönüşümlü ölç.

## Doğrulanmamış olanlar

- Gerçek pencerede açılış, animasyon, bloom, duraklatma ve kapanış denendi; fareyle sürükleme ve tekerlek elle denenmedi. Tuşların tamamı `SDL_VIDEODRIVER=dummy` ile test ediliyor (`ViewerTests`).
- Python 3.13 dışındaki sürümler yerelde denenmedi (CI, 3.10 ve 3.13'ü CPU testleriyle sınar). Başka GPU'lar denenmedi.

## Yapılabilecek işler (öncelik sırasıyla)

1. **Serbest bakış.** `trace`, kameranın tam deliğe baktığını varsayar (`theta = atan(rho)`) ve tablolar `theta ∈ [0, 90°]` kapsar. Kamerayı delikten çevirmek için `theta` ve teğet, genel ışın yönünden hesaplanmalı, `RayGrid` 180°'ye uzatılmalı.
2. **Diskin yüzey yapısı.** Türbülans yalnızca `(r, ψ)`'ye bağlı olduğundan dış kenarda (rim) dikey çizgiler olarak görünür; yüksekliğe bağlı bir bileşen eklenebilir.
3. **Kerr.** `u(φ)` düzlemsel yörünge tablosu Kerr'de geçerli değil, ayrı bir integratör ve tablo düzeni gerekir. Büyük iş, ayrı branch.

Limb darkening'in rengi değiştirmemesi eksik değil: elektron saçılmalı atmosferde `1 + 2,06 μ` yasası frekanstan bağımsızdır.

## Davranış değişiklikleri (kullanıcı geri isteyebilir)

v0.8.0:

- `--path-rays` varsayılanı 16384 → 8192 (satırlar artık kritik ışına doğru sıklaşıyor; toplam tablo belleği aynı, yarısı ışık yol süresi).
- Kritik ışının 2,5 piksel yakını her zaman 8 × 8 örneklenir.
- `--snapshot` yalnızca var olan klasöre ve `.png` uzantısına yazar; `nan`, sonsuz ve eksi değerler baştan reddedilir.

v0.7.0:

- Varsayılan renk modu kara cisim, `T_max = 4500 K`; eski görünüme en yakın: `--color-mode classic --background-r 100`.
- Yıldızlar sonsuzda (eskiden 100 M küre); gökyüzü kutbu disk ekseninde (+y).
- Gri/klasik modda parlaklık `g⁴` (eskiden `g^2.6`).
- `-`/`=` pozlama, `,`/`.` sıcaklık (eskiden kalınlık); kalınlık yalnızca `Z`/`X`.
- `--disk-rin < 6` ve `--camera-r <= --disk-rout` reddediliyor.
