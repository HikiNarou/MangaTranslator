# Perbaikan: "Missing Item" & Bubble Salah Letak / Kosong

Versi paket: **MangaTranslator 1.21.5 (COLAB-RELAY-FIX)**
Status pengujian: **234 passed, 0 failed** (baseline sebelum perbaikan: 7 passed, 203 failed)

---

## 1. Ringkasan gejala yang dilaporkan

| # | Gejala | Akar masalah | File |
|---|--------|--------------|------|
| 1 | Teks `[OpenAI-Compatible-Translate: MISSING ITEM 3]` tercetak di dalam bubble | Parser lama tidak bisa memisahkan dua indeks yang menempel pada satu baris | `core/services/translation.py` |
| 2 | Terjemahan benar tapi masuk ke bubble yang salah (kiri atas) | Indeks hasil parse bergeser, padahal indeks *i* dipetakan langsung ke bubble *i* | `core/services/translation.py` |
| 3 | Marker internal lolos sampai tahap render | Filter render membandingkan prefix `[<provider>:` yang tidak pernah cocok dengan label berhias `-Translate` / `-OCR` | `core/pipeline.py` |
| 4 | Bubble kosong untuk teks `"......."` pada ukuran font minimum 8 | `find_optimal_layout` langsung `raise` bila tidak ada ukuran yang muat; pipeline menelan error itu dan menyisakan bubble bersih tanpa teks | `core/text/layout_engine.py` |

---

## 2. Reproduksi akar masalah (sebelum perbaikan)

Respons model yang memicu bug:

```
1. It seems like my injuries have completely healed.
2. 3. You're saying that? That's a pretty strong statement.
4. Let's go! I'm coming.
```

Parser lama menghasilkan:

```python
['It seems like my injuries have completely healed.',
 "3. You're saying that? That's a pretty strong statement.",   # <- item 2 menelan item 3
 '[OpenAI-Compatible-Translate: Missing item 3]',               # <- marker dicetak ke gambar
 "Let's go! I'm coming."]
```

Hasil ini **persis** seperti tangkapan layar yang dilampirkan: bubble kiri atas berisi
`3. YOU'RE SAYING THAT?...` dan bubble kanan bawah berisi `[... MISSING ITEM 3]`.

Regex lama di `translation.py`:

```python
pattern = re.compile(
    r'^\s*(\d+)\s*[:.]\s*"?\s*(.*?)\s*"?\s*(?=\s*\n\s*\d+\s*[:.]|\s*$)',
    re.MULTILINE | re.DOTALL,
)
```

Kelemahan yang terbukti lewat eksekusi langsung:

* hanya menerima pemisah `.` dan `:` — `1) hello`, `1- hello`, `**1.** hello`, `1 hello` semuanya gagal;
* tidak bisa memecah dua item pada satu baris fisik;
* indeks yang hilang diisi string `f"[{provider}: Missing item {i}]"`;
* `except` global mengembalikan `[f"[{provider}: Parse error]"] * total_elements`.

Parser toleran yang sudah ada **hanya** dipakai oleh provider `AgentRouter` dan `Notion AI`.
Semua provider lain jatuh ke regex ketat di atas.

---

## 3. Perubahan per berkas

### 3.1 `utils/numbered_list.py` — **BARU**

Satu-satunya sumber kebenaran untuk mem-parsing daftar bernomor. Stdlib saja, tanpa dependensi baru.

API publik:

| Simbol | Fungsi |
|--------|--------|
| `parse_numbered_list(text, total)` | Mengembalikan `ParsedNumberedList` lengkap dengan diagnostik |
| `parse_numbered_list_items(text, total)` | Pembungkus tipis yang mengembalikan `List[Optional[str]]` |
| `is_internal_placeholder(text)` | Deteksi marker internal, bebas provider |
| `strip_internal_placeholders(values)` | Mengubah marker menjadi `""` |
| `ParsedNumberedList` | `items`, `missing_indices`, `unglued_indices`, `renumbered`, `summary()`, dll. |

Kemampuan parser:

* pemisah `.` `:` `)` `]` `-` `–` `—` `,` `。` `：` `，` `、` `．` dan padanan lebar penuh;
* penanda bergaya markdown: `**1.**`, `**1**.`, `_1_`, `` `1` ``, `[1]`, `(1)`, `【1】`;
* tanpa pemisah sama sekali: `1 hello`;
* beberapa item pada satu baris: `1. a 2. b 3. c`;
* **indeks menempel** (bug yang dilaporkan): `2. 3. teks` → item 2 kosong, item 3 berisi `teks`;
* pagar kode ```` ``` ```` di awal/akhir, termasuk yang menempel di ujung baris terakhir;
* penomoran mulai dari 0 atau bergeser (`2. 3. 4.` untuk 3 item) lewat renumber posisional yang dijaga `strictly_increasing`;
* baris lanjutan digabungkan ke item berjalan;
* preambel mengobrol ("Here are the translations:") diabaikan;
* tanda kutip pembungkus dilepas;
* indeks duplikat digabung, bukan dibuang.

Penjaga negatif (agar teks asli tidak dirusak):

* angka di tengah kalimat hanya diterima bila berurutan dan didahului pemisah — `1. it costs 3. 5 credits` tetap utuh;
* baris yang diawali tahun (`2020 was hard`) diperlakukan sebagai lanjutan, bukan indeks baru;
* item berisi tanda baca saja (`.......`) tidak pernah dianggap kosong;
* indeks yang hilang selalu `None` — **tidak pernah** string marker.

### 3.2 `core/services/translation.py`

| Lokasi | Sebelum | Sesudah |
|--------|---------|---------|
| `_parse_llm_response_unified` | Regex ketat untuk semua provider selain AgentRouter/Notion AI | `parse_numbered_list` untuk **semua** provider (P-12) |
| Item hilang | `f"[{provider}: Missing item {i}]"` | `""` |
| Fallback `except` | `[f"[{provider}: Parse error]"] * n` | `[""] * n` |
| `_parse_rosetta_response` (cabang JSON) | `f"[{provider}: Missing item {i}]"` | `""` |
| `_perform_llm_ocr` gagal | `[f"[{provider}: OCR failed]"] * n` | `["[OCR FAILED]"] * n` (sentinel yang sudah dikenali pipeline) |
| Fallback kegagalan terjemahan | Marker berlabel provider | `"[OCR FAILED]"` / `"[Translation failed]"` |
| `ocr_failed_indices` | Perbandingan string literal | `not text.strip() or is_internal_placeholder(text)` |
| `_check_ocr_failure` | Perbandingan string literal | Berbasis `is_internal_placeholder` |

Diagnostik baru dicatat ke log: ringkasan parse, `unglued_indices`, `renumbered`, `missing_indices`.

### 3.3 `core/pipeline.py`

* Impor `is_internal_placeholder`.
* Fungsi baru `_is_unrenderable_translation(text, provider_tag=None)` — gerbang tunggal, bebas provider, yang menolak: string kosong, `[OCR FAILED]`, `[Empty response / no content]`, `API Error...`, `[Translation Error...`, semua marker internal, serta prefix provider lama (dipertahankan sebagai jaring pengaman).
* Fungsi baru `_valid_translations(...)` menggantikan dua blok list-comprehension identik.
* Konstanta `INVALID_TRANSLATION_VALUES` diangkat ke tingkat modul.
* Penjaga baru: bila jumlah potongan gambar tidak sama dengan jumlah elemen terurut, kejadian itu dicatat dengan jelas alih-alih menggeser semua terjemahan secara diam-diam.

**Inti masalah #3:** label provider dihias menjadi `"<provider>-OCR"` dan `"<provider>-Translate"` sebelum dikirim,
sehingga `text.startswith(f"[{config.translation.provider}:")` **tidak pernah** cocok dan marker lolos ke render.
Terbukti lewat eksekusi:

```
'[OpenAI-Compatible: Missing item 3]'            suppressed=True
'[OpenAI-Compatible-Translate: Missing item 3]'  suppressed=False   <-- lolos
'[OpenAI-Compatible-OCR: Missing item 3]'        suppressed=False   <-- lolos
```

### 3.4 `core/text/layout_engine.py`

Konstanta baru:

```python
ABSOLUTE_MIN_FONT_SIZE      = 4
EMERGENCY_MIN_FONT_SIZE     = 4
EMERGENCY_HEIGHT_TOLERANCE  = 1.30
EMERGENCY_WIDTH_TOLERANCE   = 1.15
ENABLE_EMERGENCY_SHRINK     = True   # matikan via MT_DISABLE_EMERGENCY_SHRINK=1
```

`find_optimal_layout` kini bertingkat:

1. **Sanitasi input** — `min`/`max` dipaksa `int`, dijepit ke `ABSOLUTE_MIN_FONT_SIZE`, dan **ditukar** bila `min > max`.
   Sebelumnya konfigurasi terbalik membuat loop pencarian biner tidak pernah berjalan sama sekali.
2. **Tahap 1** — pencarian biner asli pada `[min, max]`. Perilaku identik dengan sebelumnya.
3. **Tahap 2** — penyusutan darurat satu langkah demi satu langkah di bawah `min_font_size` sampai `EMERGENCY_MIN_FONT_SIZE`.
4. **Tahap 3** — upaya terakhir dengan toleransi luapan terbatas (tinggi +30%, lalu lebar +15%).
5. `RenderingError` hanya dilempar bila benar-benar mustahil.

Logika `check_fit` dan deteksi tabrakan mask dipindahkan apa adanya ke helper `_attempt(...)` —
tidak ada perubahan perilaku pada jalur sukses. Nilai balik menambahkan kunci `fit_mode`
(`"normal"` / `"emergency_shrink"` / `"overflow_tolerated"`).

### 3.5 `utils/endpoints/agent_router.py`

`parse_agent_router_numbered_list` kini mendelegasikan ke `parse_numbered_list_items`.
Nama publik, tanda tangan, kontrak `List[Optional[str]]`, ekspor `__all__`, serta simbol
`_ITEM_RE` dan `_FENCE_CLOSE_RE` dipertahankan demi kompatibilitas mundur.

Cacat yang ikut hilang:

* cabang `_NUM_START_RE` yang **membuang** teks sah (`pass  # Don't set anything`);
* pemecahan satu baris (P-05) yang sebelumnya hanya aktif jika `"\n" not in text`.

### 3.6 `tests/conftest.py` — khusus pengujian

* `scipy` distub sebagai **paket** (`__path__`) + submodul `scipy.ndimage`, memperbaiki
  `No module named 'scipy.ndimage'; 'scipy' is not a package` (186 kegagalan pada baseline).
* `sklearn` + `sklearn.cluster` (`KMeans`, `DBSCAN`).
* `gradio` + `gradio.themes` dengan `__getattr__` PEP 562 permisif (5 kegagalan pada baseline).

Tidak ada kode produksi yang tersentuh oleh perubahan ini.

---

## 4. Berkas uji baru

### `tests/test_numbered_list.py` — 31 kasus parser + 14 kasus deteksi marker

Mencakup kasus bug yang dilaporkan secara verbatim, seluruh varian pemisah, dekorasi markdown,
pemisah hilang, jawaban satu baris, pagar kode, penomoran bergeser/nol, item multi-baris,
indeks duplikat, serta penjaga negatif (`1. it costs 3. 5 credits`, `2020 was hard`, `.......`).

Invarian yang diuji:

* panjang hasil **selalu** sama dengan `total_elements`;
* tidak ada satu pun item yang berisi string marker.

### `tests/test_layout_fallback.py` — 14 kasus

Menjalankan seluruh tangga fallback melalui `check_fit` palsu, sehingga alur kendali asli teruji
tanpa memerlukan Skia/HarfBuzz. Mencakup jalur sukses yang tidak berubah, penyusutan darurat,
batas lantai keras, toleransi luapan berbatas, penukaran `min`/`max` terbalik, penjepitan nilai
nol/negatif, nilai non-numerik, dan tombol nonaktif `ENABLE_EMERGENCY_SHRINK`.

### `tests/test_integration_agent_router_notion.py` — diperbarui

`test_legacy_providers_keep_legacy_parser` **mengkodekan bug tersebut** — ia menyatakan
`any("Missing" in r for r in result)` untuk `1) hello\n2) world`. Uji itu diganti menjadi
`test_legacy_providers_also_use_tolerant_parser` dan ditambah dua uji regresi:
`test_no_provider_emits_missing_item_markers` serta `test_glued_index_reported_bug`.

---

## 5. Hasil pengujian

| | Baseline | Setelah perbaikan |
|---|---|---|
| Lulus | 7 | **234** |
| Gagal | 203 | **0** |

Seluruh assertion anti-regresi yang sudah ada tetap dipertahankan, termasuk
`assert result[2] != "[AgentRouter: Missing item 3]"` dan kasus pemisah P-01..P-06.

---

## 6. Jangkauan perubahan

**Berkas baru (3)**

* `utils/numbered_list.py`
* `tests/test_numbered_list.py`
* `tests/test_layout_fallback.py`

**Berkas diubah (6)**

* `core/services/translation.py`
* `core/pipeline.py`
* `core/text/layout_engine.py`
* `utils/endpoints/agent_router.py`
* `tests/conftest.py`
* `tests/test_integration_agent_router_notion.py`

**Tidak disentuh:** deteksi, pembersihan, inpainting, penyortiran urutan baca, drawing engine,
font manager, relay server, seluruh modul UI, konfigurasi, dan `requirements.txt`
(tidak ada dependensi baru).

---

## 7. Cara memverifikasi

```bash
pytest tests/test_numbered_list.py tests/test_layout_fallback.py -v
pytest tests -q
```

Untuk mengembalikan perilaku ketat lama pada mesin layout:

```bash
export MT_DISABLE_EMERGENCY_SHRINK=1
```

---

## 8. Catatan operasional

* Bila sebuah indeks benar-benar hilang dari respons model, bubble tersebut kini **dibiarkan bersih**
  (tanpa teks marker) dan dicatat di log — jauh lebih baik daripada mencetak teks diagnostik ke karya seni.
* Nilai `min_font_size` yang terlalu besar tidak lagi menghasilkan bubble kosong; mesin akan menyusut
  sampai ukuran 4 lalu, bila perlu, meluap terbatas. Untuk keterbacaan terbaik pada gambar resolusi tinggi,
  menaikkan `max_font_size` tetap merupakan pengaturan yang disarankan.
* Log kini menyebutkan `fit_mode` sehingga mudah mengetahui bubble mana yang memakai jalur darurat.
