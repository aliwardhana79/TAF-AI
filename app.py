from datetime import datetime, timezone, timedelta
import json
import os
import re
import time

from google import genai
from google.genai import types
from google.genai.errors import ServerError
import pandas as pd
import requests
import streamlit as st


# ==========================================
# KONFIGURASI HALAMAN STREAMLIT
# ==========================================
st.set_page_config(
    page_title="Agen Cuaca Bandara (TAF AI)",
    page_icon="✈️",
    layout="wide",
)

FILE_RIWAYAT = "riwayat_taf.json"
FILE_BANDARA = "bandara_bmkg.json"


def muat_data_bandara() -> tuple[dict, dict]:
  """Memuat daftar bandara dan koordinat dari bandara_bmkg.json (dengan fallback bawaan)."""
  fallback_daftar = {
      "WIII": "Soekarno-Hatta (Jakarta)",
      "WIHH": "Halim Perdanakusuma (Jakarta)",
      "WARR": "Juanda (Surabaya)",
      "WADD": "I Gusti Ngurah Rai (Bali)",
      "WAAA": "Sultan Hasanuddin (Makassar)",
      "WIMM": "Kualanamu (Medan)",
      "WITT": "Sultan Iskandar Muda (Banda Aceh)",
      "WIBB": "Sultan Syarif Kasim II (Pekanbaru)",
      "WIEE": "Minangkabau (Padang)",
      "WIPP": "Sultan Mahmud Badaruddin II (Palembang)",
      "WAHI": "Yogyakarta International (YIA)",
      "WAHS": "Jenderal Ahmad Yani (Semarang)",
      "WIOO": "Supadio (Pontianak)",
      "WALL": "Sepinggan (Balikpapan)",
      "WAOO": "Syamsudin Noor (Banjarmasin)",
      "WADL": "Zainuddin Abdul Madjid (Lombok)",
      "WATT": "El Tari (Kupang)",
      "WAMM": "Sam Ratulangi (Manado)",
      "WAPP": "Pattimura (Ambon)",
      "WABB": "Frans Kaisiepo (Biak)",
      "WAJJ": "Sentani (Jayapura)",
  }
  fallback_koordinat = {
      "WIII": (-6.1256, 106.6559),
      "WIHH": (-6.2666, 106.8910),
      "WARR": (-7.3798, 112.7869),
      "WADD": (-8.7482, 115.1672),
      "WAAA": (-5.0616, 119.5540),
      "WIMM": (3.6422, 98.8853),
      "WITT": (5.5235, 95.4204),
      "WIBB": (0.4608, 101.4445),
      "WIEE": (-0.7869, 100.2805),
      "WIPP": (-2.8983, 104.6999),
      "WAHI": (-7.9056, 110.0544),
      "WAHS": (-6.9714, 110.3741),
      "WIOO": (-0.1507, 109.4039),
      "WALL": (-1.2683, 116.8945),
      "WAOO": (-3.4424, 114.7626),
      "WADL": (-8.7573, 116.2767),
      "WATT": (-10.1716, 123.6712),
      "WAMM": (1.5493, 124.9259),
      "WAPP": (-3.7103, 128.0891),
      "WABB": (-1.1900, 136.1080),
      "WAJJ": (-2.5769, 140.5164),
  }

  if os.path.exists(FILE_BANDARA):
    try:
      with open(FILE_BANDARA, "r", encoding="utf-8") as f:
        data = json.load(f)
      daftar = {k: v["nama"] for k, v in data.items() if "nama" in v}
      koordinat = {
          k: (v["lat"], v["lon"])
          for k, v in data.items()
          if "lat" in v and "lon" in v
      }
      if daftar:
        return daftar, koordinat
    except (json.JSONDecodeError, OSError, KeyError, TypeError):
      pass

  return fallback_daftar, fallback_koordinat


DAFTAR_BANDARA_UTAMA, KOORDINAT_BANDARA_LOKAL = muat_data_bandara()


def kirim_pesan_aman(chat_session, prompt: str, maks_coba: int = 3):
  """Mengirim pesan ke Gemini dengan retry otomatis jika server 503 sibuk."""
  for percobaan in range(1, maks_coba + 1):
    try:
      return chat_session.send_message(prompt)
    except ServerError as e:
      if "503" in str(e) and percobaan < maks_coba:
        jeda = percobaan * 3  # 3 detik, 6 detik, dst.
        st.toast(
            f"Server Gemini sibuk (503). Mencoba ulang dalam {jeda} detik..."
            f" ({percobaan}/{maks_coba})"
        )
        time.sleep(jeda)
      else:
        raise e


# ==========================================
# FUNGSI BANTU KONVERSI ICAO (100% PYTHON)
# ==========================================
def format_vis_icao(vis_meter: float) -> str:
  """Membulatkan jarak pandang ke bawah sesuai aturan baku ICAO Annex 3."""
  if vis_meter is None:
    return "////"
  if vis_meter >= 10000:
    return "9999"
  if vis_meter >= 5000:
    return f"{int(vis_meter // 1000) * 1000:04d}"
  if vis_meter >= 800:
    return f"{int(vis_meter // 100) * 100:04d}"
  return f"{int(vis_meter // 50) * 50:04d}"


def format_angin_icao(arah_deg: float, kec_kt: float) -> str:
  if arah_deg is None or kec_kt is None:
    return "/////"
  spd = int(round(kec_kt))
  if spd < 1:
    return "00000KT"
  arah = int(round(arah_deg / 10.0) * 10) % 360
  if arah == 0:
    arah = 360
  return f"{arah:03d}{spd:02d}KT"


def format_awan_icao(persen_rendah: float, is_cb: bool = False) -> str:
  if persen_rendah is None:
    return ""
  cb_suffix = "CB" if is_cb else ""
  if persen_rendah <= 37:
    return f"FEW020{cb_suffix}"
  if persen_rendah <= 50:
    return f"SCT020{cb_suffix}"
  if persen_rendah <= 87:
    return f"BKN020{cb_suffix}"
  return f"OVC020{cb_suffix}"


def ekstrak_parameter_utama(sandi: str) -> dict:
  """Mengekstrak angin (arah, kecepatan) dan visibility (meter) dari baris pertama METAR/TAF."""
  hasil = {"arah": None, "kec": None, "vis": None}

  match_angin = re.search(r"\b(\d{3}|VRB)(\d{2})(?:G\d{2})?KT\b", sandi)
  if match_angin:
    arah_str, kec_str = match_angin.groups()
    hasil["kec"] = int(kec_str)
    hasil["arah"] = None if arah_str == "VRB" else int(arah_str)

  match_vis = re.search(r"(?<![/\d])(\d{4})(?![/\dZ])", sandi)
  if match_vis:
    hasil["vis"] = int(match_vis.group(1))
  elif "CAVOK" in sandi:
    hasil["vis"] = 9999

  return hasil


def selisih_sudut_terpendek(arah1: int, arah2: int) -> int:
  """Menghitung selisih sudut terkecil (0–180°) agar 350° dan 010° dihitung 20°, bukan 340°."""
  diff = abs(arah1 - arah2) % 360
  return 360 - diff if diff > 180 else diff


def hitung_skor_verifikasi(teks_taf: str, daftar_metar: list[str]) -> str:
  """Menghitung MAE Angin (kecepatan & arah) serta akurasi Visibility TAF terhadap kumpulan METAR."""
  grup_dasar = re.split(r"\b(BECMG|TEMPO|PROB\d{2})\b", teks_taf)[0]
  taf = ekstrak_parameter_utama(grup_dasar)

  err_kec = []
  err_arah = []
  err_vis = []
  vis_cocok_kategori = 0
  vis_total = 0

  for metar in daftar_metar:
    obs = ekstrak_parameter_utama(metar)

    if taf["kec"] is not None and obs["kec"] is not None:
      err_kec.append(abs(taf["kec"] - obs["kec"]))

    if taf["arah"] is not None and obs["arah"] is not None and obs["kec"] > 0:
      err_arah.append(selisih_sudut_terpendek(taf["arah"], obs["arah"]))

    if taf["vis"] is not None and obs["vis"] is not None:
      err_vis.append(abs(taf["vis"] - obs["vis"]))
      vis_total += 1
      kat_taf = 0 if taf["vis"] < 1500 else (1 if taf["vis"] < 5000 else 2)
      kat_obs = 0 if obs["vis"] < 1500 else (1 if obs["vis"] < 5000 else 2)
      if kat_taf == kat_obs:
        vis_cocok_kategori += 1

  mae_kec = f"{sum(err_kec)/len(err_kec):.2f} KT" if err_kec else "N/A"
  mae_arah = f"{sum(err_arah)/len(err_arah):.1f}°" if err_arah else "N/A"
  mae_vis = f"{sum(err_vis)/len(err_vis):.0f} m" if err_vis else "N/A"
  akurasi_kat = (
      f"{(vis_cocok_kategori/vis_total)*100:.1f}%" if vis_total else "N/A"
  )

  return (
      f"- MAE Kecepatan Angin: {mae_kec} (n={len(err_kec)} observasi)\n"
      f"- MAE Arah Angin: {mae_arah} (n={len(err_arah)} observasi)\n"
      f"- MAE Visibility: {mae_vis} (n={vis_total} observasi)\n"
      "- Akurasi Kategori Visibility (<1500 / 1500–4999 / ≥5000 m):"
      f" {akurasi_kat}"
  )


def konversi_wmo_ke_icao(kode_wmo: int) -> tuple[str, bool]:
  peta_wmo = {
      0: ("", False),
      1: ("", False),
      2: ("", False),
      3: ("", False),
      45: ("FG", False),
      48: ("FZFG", False),
      51: ("", False),
      53: ("", False),
      55: ("", False),
      61: ("-RA", False),
      63: ("RA", False),
      65: ("+RA", False),
      80: ("-SHRA", False),
      81: ("SHRA", False),
      82: ("+SHRA", False),
      95: ("TSRA", True),
      96: ("TSGR", True),
      99: ("+TSGR", True),
  }
  return peta_wmo.get(kode_wmo, ("", False))


# ==========================================
# ALAT BANTU (TOOLS) UNTUK AGEN AI
# ==========================================
def ambil_metar_taf_bmkg(kode_icao: str) -> tuple[str | None, str | None]:
  """Mengambil METAR dan TAF terbaru dari web-aviation.bmkg.go.id secara terpisah dengan diagnostik."""
  token = os.environ.get("BMKG_API_TOKEN")
  if not token:
    try:
      token = st.secrets.get("BMKG_API_TOKEN")
    except Exception:
      token = None

  if not token:
    st.warning("BMKG_API_TOKEN tidak ditemukan di environment variable / Streamlit Secrets.")
    return None, None

  kode = kode_icao.upper().strip()
  sekarang = datetime.now(timezone.utc)
  awal = sekarang - timedelta(hours=24)
  params = {
      "from": awal.strftime("%Y-%m-%d %H:%M:%S"),
      "to": sekarang.strftime("%Y-%m-%d %H:%M:%S"),
      "format": "json",
  }
  headers = {
      "accept": "application/json",
      "Authorization": f"Bearer {token}",
  }

  metar_raw = None
  taf_raw = None

  # 1. Ambil METAR secara terpisah
  try:
    r_m = requests.get(
        f"https://web-aviation.bmkg.go.id/api/v1/metar/{kode}",
        params=params,
        headers=headers,
        timeout=15,
    )
    if r_m.status_code == 200:
      payload_m = r_m.json()
      if isinstance(payload_m, dict):
        data_m = payload_m.get(kode, [])
        if data_m:
          metar_raw = data_m[0].get("data_text")
      else:
        st.warning(f"BMKG METAR {kode} kosong: {payload_m}")
    else:
      st.warning(f"BMKG METAR {kode} gagal: HTTP {r_m.status_code}")
  except (requests.exceptions.RequestException, ValueError) as e:
    st.warning(f"Koneksi BMKG METAR gagal: {e}")

  # 2. Ambil TAF secara terpisah (tetap jalan walau METAR kosong / [])
  try:
    r_t = requests.get(
        f"https://web-aviation.bmkg.go.id/api/v1/taf/{kode}",
        params=params,
        headers=headers,
        timeout=15,
    )
    if r_t.status_code == 200:
      payload_t = r_t.json()
      if isinstance(payload_t, dict):
        data_t = payload_t.get(kode, [])
        if data_t:
          taf_raw = data_t[0].get("data_text")
      else:
        st.warning(f"BMKG TAF {kode} kosong: {payload_t}")
    else:
      st.warning(f"BMKG TAF {kode} gagal: HTTP {r_t.status_code}")
  except (requests.exceptions.RequestException, ValueError) as e:
    st.warning(f"Koneksi BMKG TAF gagal: {e}")

  return metar_raw, taf_raw


def ambil_metar_taf(kode_icao: str) -> str:
  """Mengambil METAR/TAF utama dari BMKG (jika token tersedia) dengan fallback dan koordinat dari NOAA/lokal."""
  kode = kode_icao.upper().strip()
  metar_bmkg, taf_bmkg = ambil_metar_taf_bmkg(kode)

  url_metar = f"https://aviationweather.gov/api/data/metar?ids={kode}&format=json"
  url_taf = f"https://aviationweather.gov/api/data/taf?ids={kode}"

  lat, lon, nama = None, None, kode
  metar_noaa, taf_noaa = "Tidak ada data METAR.", "Tidak ada data TAF resmi."

  try:
    res_metar = requests.get(url_metar, timeout=10)
    res_metar.raise_for_status()
    data_json = res_metar.json()
    if data_json:
      info = data_json[0]
      metar_noaa = info.get("rawOb", metar_noaa)
      lat = info.get("lat")
      lon = info.get("lon")
      nama = info.get("name", kode)

    if not taf_bmkg:
      res_taf = requests.get(url_taf, timeout=10)
      res_taf.raise_for_status()
      taf_noaa = res_taf.text.strip() or taf_noaa
  except requests.exceptions.RequestException as e:
    if not metar_bmkg and not taf_bmkg and kode not in KOORDINAT_BANDARA_LOKAL:
      return f"Gagal mengambil data BMKG/NOAA untuk {kode}: {e}"

  # Gunakan koordinat lokal dari bandara_bmkg.json jika tidak tersedia dari NOAA
  if (lat is None or lon is None) and kode in KOORDINAT_BANDARA_LOKAL:
    lat, lon = KOORDINAT_BANDARA_LOKAL[kode]
    nama = DAFTAR_BANDARA_UTAMA.get(kode, kode)

  metar_final = metar_bmkg if metar_bmkg else metar_noaa
  taf_final = taf_bmkg if taf_bmkg else taf_noaa
  sumber_metar = "BMKG" if metar_bmkg else "NOAA"
  sumber_taf = "BMKG" if taf_bmkg else "NOAA"

  return (
      f"Bandara: {nama} ({kode})\n"
      f"Koordinat: lat={lat}, lon={lon}\n"
      f"METAR Resmi ({sumber_metar}): {metar_final}\n"
      f"TAF Resmi ({sumber_taf}):\n{taf_final}"
  )


def ambil_prediksi_open_meteo(lat: float, lon: float) -> str:
  """Mengambil prediksi per jam dari 3 model (ECMWF 9km, GFS, ICON 13km) beserta nilai CAPE."""
  url = "https://api.open-meteo.com/v1/forecast"
  params = {
      "latitude": lat,
      "longitude": lon,
      "models": "ecmwf_ifs,gfs_seamless,icon_global",
      "hourly": (
          "wind_speed_10m,wind_direction_10m,visibility,precipitation,"
          "showers,weather_code,cloud_cover_low,cape"
      ),
      "wind_speed_unit": "kn",
      "forecast_hours": 30,
      "timezone": "UTC",
  }

  try:
    res = requests.get(url, params=params, timeout=15)
    res.raise_for_status()
    hourly = res.json().get("hourly", {})
    times = hourly.get("time", [])

    baris = [
        "WAKTU_UTC | ECMWF_9km (ANGIN VIS WX AWAN CAPE) | GFS (ANGIN VIS WX"
        " AWAN CAPE) | ICON_13km (ANGIN VIS WX AWAN CAPE)"
    ]

    for i in range(len(times)):
      waktu = times[i].replace("T", " ")

      def ekstrak_model(suffix: str) -> str:
        angin = format_angin_icao(
            hourly.get(f"wind_direction_10m_{suffix}", [None] * len(times))[i],
            hourly.get(f"wind_speed_10m_{suffix}", [None] * len(times))[i],
        )
        vis = format_vis_icao(
            hourly.get(f"visibility_{suffix}", [None] * len(times))[i]
        )
        wmo = hourly.get(f"weather_code_{suffix}", [0] * len(times))[i]
        wx, is_cb = konversi_wmo_ke_icao(wmo if wmo is not None else 0)
        cape = hourly.get(f"cape_{suffix}", [None] * len(times))[i]
        cape_val = int(round(cape)) if cape is not None else 0

        # Jika CAPE tinggi (>= 1000 J/kg) & ada sinyal presipitasi, tandai potensi CB
        if cape_val >= 1000 and wx:
          is_cb = True

        awan = format_awan_icao(
            hourly.get(f"cloud_cover_low_{suffix}", [None] * len(times))[i],
            is_cb=is_cb,
        )
        wx_str = wx if wx else "-"
        return f"{angin} {vis} {wx_str} {awan} CAPE:{cape_val}"

      ec_str = ekstrak_model("ecmwf_ifs")
      gfs_str = ekstrak_model("gfs_seamless")
      icon_str = ekstrak_model("icon_global")

      baris.append(f"{waktu} | {ec_str} | {gfs_str} | {icon_str}")

    return "\n".join(baris)
  except requests.exceptions.RequestException as e:
    return f"Gagal mengambil data multi-model Open-Meteo: {e}"


def simpan_draf_taf(kode_icao: str, draf_taf_ai: str, taf_resmi_noaa: str) -> str:
  """Menyimpan draf TAF AI dan TAF resmi NOAA ke file JSON untuk verifikasi keesokan harinya."""
  kode = kode_icao.upper().strip()
  riwayat = []
  if os.path.exists(FILE_RIWAYAT):
    try:
      with open(FILE_RIWAYAT, "r", encoding="utf-8") as f:
        riwayat = json.load(f)
    except (json.JSONDecodeError, OSError):
      riwayat = []

  entri = {
      "kode_icao": kode,
      "waktu_simpan_utc": datetime.now(timezone.utc).strftime(
          "%Y-%m-%d %H:%M UTC"
      ),
      "draf_taf_ai": draf_taf_ai.strip(),
      "taf_resmi_noaa": taf_resmi_noaa.strip(),
  }
  riwayat.append(entri)

  with open(FILE_RIWAYAT, "w", encoding="utf-8") as f:
    json.dump(riwayat, f, indent=2, ensure_ascii=False)

  return f"Berhasil menyimpan draf TAF {kode} ke {FILE_RIWAYAT}."


def verifikasi_taf_dengan_metar(kode_icao: str) -> str:
  """Mengambil draf TAF terakhir dari JSON dan memverifikasinya terhadap METAR 24 jam NOAA."""
  kode = kode_icao.upper().strip()
  if not os.path.exists(FILE_RIWAYAT):
    return (
        f"File {FILE_RIWAYAT} belum ditemukan. Buat dan simpan draf TAF"
        " terlebih dahulu."
    )

  try:
    with open(FILE_RIWAYAT, "r", encoding="utf-8") as f:
      riwayat = json.load(f)
  except (json.JSONDecodeError, OSError) as e:
    return f"Gagal membaca {FILE_RIWAYAT}: {e}"

  catatan_bandara = [item for item in riwayat if item.get("kode_icao") == kode]
  if not catatan_bandara:
    return f"Belum ada draf TAF tersimpan untuk bandara {kode}."

  terakhir = catatan_bandara[-1]
  try:
    res_noaa = requests.get(
        f"https://aviationweather.gov/api/data/metar?ids={kode}&hours=24",
        timeout=10,
    )
    res_noaa.raise_for_status()
    metar_24j = res_noaa.text.strip() or "Tidak ada riwayat METAR aktual."
  except requests.exceptions.RequestException as e:
    return f"Gagal mengambil riwayat METAR dari NOAA: {e}"

  daftar_metar = [
      baris.strip()
      for baris in metar_24j.splitlines()
      if baris.strip().startswith("METAR") or baris.strip().startswith("SPECI")
  ]

  skor_ai = hitung_skor_verifikasi(terakhir["draf_taf_ai"], daftar_metar)
  skor_noaa = hitung_skor_verifikasi(terakhir["taf_resmi_noaa"], daftar_metar)

  return (
      f"=== DATA TERSIMPAN ({terakhir['waktu_simpan_utc']}) ===\n"
      f"Draf TAF AI:\n{terakhir['draf_taf_ai']}\n\n"
      f"TAF Resmi NOAA:\n{terakhir['taf_resmi_noaa']}\n\n"
      f"=== SKOR MATEMATIS PYTHON (Grup Dasar vs {len(daftar_metar)}"
      " METAR/SPECI) ===\n"
      f"[Draf TAF AI]\n{skor_ai}\n\n"
      f"[TAF Resmi NOAA]\n{skor_noaa}\n\n"
      f"=== METAR/SPECI AKTUAL 24 JAM TERAKHIR ({kode}) ===\n"
      f"{metar_24j}"
  )


# ==========================================
# INISIALISASI AGEN DI STREAMLIT
# ==========================================
def dapatkan_client_dan_chat():
  api_key = os.environ.get("GEMINI_API_KEY") or st.secrets.get(
      "GEMINI_API_KEY"
  )
  if not api_key:
    st.error("GEMINI_API_KEY belum diatur di environment variable atau Secrets.")
    st.stop()

  client = genai.Client(api_key=api_key)
  instruksi_sistem = """
    Anda adalah asisten meteorologi penerbangan dan evaluator prakiraan cuaca.

    A. JIKA pengguna meminta analisis / perbandingan TAF baru:
       1. Panggil `ambil_metar_taf(kode_icao)`.
       2. Jika koordinat tersedia, panggil `ambil_prediksi_open_meteo(lat, lon)`.
       3. Susun **Draf TAF AI** hanya dengan merangkai token sandi dari `ambil_prediksi_open_meteo` (dilarang mengubah angka, dilarang menulis 10000).
       4. ATURAN `BECMG` / `TEMPO` (Wajib Dipatuhi):
          - DILARANG membuat `BECMG` angin untuk perubahan kecil (< 60° dan < 10 KT). `BECMG` angin HANYA dibuat jika arah berubah ≥ 60° (saat kecepatan ≥ 10 KT) ATAU kecepatan berubah ≥ 10 KT.
          - Buat `TEMPO` (1–4 jam) apabila salah satu model memprediksi cuaca signifikan (`RA`, `+RA`, `SHRA`, `+SHRA`, `TSRA`) atau penurunan jarak pandang ke ≤ 5000 m.
          - Jika tidak ada perubahan angin/visibilitas/awan yang melampaui ambang batas di atas, JANGAN paksa membuat baris `BECMG`.
       5. Wajib panggil `simpan_draf_taf(kode_icao, draf_taf_ai, taf_resmi_noaa)`.
       6. Susun Draf TAF AI 100% hanya dari keluaran `ambil_prediksi_open_meteo`. Dilarang menyalin angin, jarak pandang, awan, atau waktu TEMPO/BECMG dari TAF Resmi.
       7. Gunakan header waktu terbit (issued time) dan periode berlaku (validity period) yang sama dengan TAF Resmi (jika tersedia), tetapi seluruh isi prakiraan cuaca wajib 100% hanya dari data `ambil_prediksi_open_meteo`.
       8. Jangan gunakan tag HTML seperti <br> di dalam tabel Markdown.
       9. Data dari `ambil_prediksi_open_meteo` memuat perbandingan 3 model: **ECMWF_9km**, **GFS**, dan **ICON_13km** beserta nilai **CAPE**.
      10. Gunakan pendekatan konsensus (*ensemble*): prioritaskan `TEMPO` untuk cuaca signifikan (`TSRA`/`SHRA`/`RA`) jika **minimal 2 model sepakat** atau jika ada sinyal konvektif kuat (`CAPE >= 1000` disertai hujan). Jelaskan secara singkat di bagian Evaluasi ketika ketiga model berbeda.
      11. Jika kecepatan angin < 3 KT, gunakan `VRB` (contoh: `VRB02KT`).
      12. Jika TAF resmi tidak tersedia, gunakan siklus validitas baku 24 jam BMKG (contoh: `06/06(+1)` atau `12/12(+1)`), bukan rentang jam acak.
      13. Tampilkan hasil dalam 4 bagian rapi: Data Mentah Resmi, Draf TAF AI, Tabel Perbandingan (Draf AI vs TAF Forecaster), dan Evaluasi Singkat.

    B. JIKA pengguna meminta verifikasi / evaluasi akurasi:
       1. Panggil `verifikasi_taf_dengan_metar(kode_icao)`.
       2. Bandingkan Draf TAF AI dan TAF Resmi terhadap METAR aktual 24 jam terakhir menggunakan skor matematis dari Python.
       3. Berikan Tabel Skor Akurasi dan kesimpulan mana yang lebih akurat. Jangan gunakan tag HTML seperti <br> di dalam tabel Markdown.

    Gunakan hanya data dari alat. Jangan mengarang angka di luar keluaran API.
    """
  config = types.GenerateContentConfig(
      system_instruction=instruksi_sistem,
      tools=[
          ambil_metar_taf,
          ambil_prediksi_open_meteo,
          simpan_draf_taf,
          verifikasi_taf_dengan_metar,
      ],
      temperature=0.1,
  )
  chat = client.chats.create(model="gemini-3.5-flash-lite", config=config)
  return client, chat


# ==========================================
# ANTARMUKA PENGGUNA (FRONTEND)
# ==========================================
st.title("✈️ Asisten Cuaca Bandara (Generator & Verifikator TAF)")
st.caption(
    "Data Real-Time BMKG/NOAA vs 3 Model Numerik Open-Meteo (ECMWF 9km, GFS,"
    " ICON 13km)"
)

# Sidebar
with st.sidebar:
  st.header("Panel Kontrol")
  kode_icao = st.selectbox(
      "Pilih Bandara",
      options=list(DAFTAR_BANDARA_UTAMA.keys()),
      format_func=lambda k: f"{k} — {DAFTAR_BANDARA_UTAMA[k]}",
  )

  col1, col2 = st.columns(2)
  with col1:
    tombol_buat = st.button(
        "Buat & Bandingkan", width="stretch", type="primary"
    )
  with col2:
    tombol_verif = st.button("Verifikasi 24 Jam", width="stretch")

# Buat 2 Tab Utama
tab_chat, tab_dashboard = st.tabs(
    ["🤖 Asisten & Verifikasi", "📊 Dashboard Analitik"]
)

# ------------------------------------------
# TAB 1: ASISTEN & VERIFIKASI
# ------------------------------------------
with tab_chat:
  if (
      "genai_client" not in st.session_state
      or "chat_session" not in st.session_state
  ):
    st.session_state.genai_client, st.session_state.chat_session = (
        dapatkan_client_dan_chat()
    )
  if "messages" not in st.session_state:
    st.session_state.messages = []

  if tombol_buat and kode_icao:
    st.session_state.genai_client, st.session_state.chat_session = (
        dapatkan_client_dan_chat()
    )
    prompt_aksi = (
        "Buat draf TAF, bandingkan dengan TAF resmi NOAA, dan simpan riwayat"
        f" untuk bandara {kode_icao}."
    )
    st.session_state.messages.append({"role": "user", "content": prompt_aksi})
    with st.spinner(
        f"Menarik data BMKG/NOAA & 3 model Open-Meteo untuk {kode_icao}..."
    ):
      try:
        respon = kirim_pesan_aman(st.session_state.chat_session, prompt_aksi)
        st.session_state.messages.append(
            {"role": "assistant", "content": respon.text}
        )
      except ServerError:
        st.error(
            "Server Gemini sedang mengalami lonjakan trafik (503). Silakan"
            " tunggu sebentar lalu klik tombol lagi."
        )

  if tombol_verif and kode_icao:
    prompt_aksi = (
        f"Verifikasi akurasi draf TAF tersimpan untuk bandara {kode_icao}"
        " terhadap METAR/SPECI aktual 24 jam terakhir."
    )
    st.session_state.messages.append({"role": "user", "content": prompt_aksi})
    with st.spinner(
        f"Memverifikasi {kode_icao} dengan METAR/SPECI 24 jam terakhir..."
    ):
      try:
        respon = kirim_pesan_aman(st.session_state.chat_session, prompt_aksi)
        st.session_state.messages.append(
            {"role": "assistant", "content": respon.text}
        )
      except ServerError:
        st.error(
            "Server Gemini sedang mengalami lonjakan trafik (503). Silakan"
            " tunggu sebentar lalu klik tombol lagi."
        )

  for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
      st.markdown(msg["content"])

  if prompt_user := st.chat_input(
      "Tanya lanjutan atau ketik kode ICAO lain (contoh: Bandingkan TAF"
      " WADD)..."
  ):
    st.session_state.messages.append({"role": "user", "content": prompt_user})
    with st.chat_message("user"):
      st.markdown(prompt_user)

    with st.chat_message("assistant"):
      with st.spinner("Agen sedang menganalisis..."):
        try:
          respon = kirim_pesan_aman(st.session_state.chat_session, prompt_user)
          st.markdown(respon.text)
          st.session_state.messages.append(
              {"role": "assistant", "content": respon.text}
          )
        except ServerError:
          st.error(
              "Server Gemini sedang mengalami lonjakan trafik (503). Silakan"
              " tunggu sebentar lalu coba lagi."
          )

# ------------------------------------------
# TAB 2: DASHBOARD ANALITIK & UNDUH CSV
# ------------------------------------------
with tab_dashboard:
  st.subheader("Ringkasan Riwayat TAF Tersimpan")

  if not os.path.exists(FILE_RIWAYAT):
    st.info(
        "Belum ada data di `riwayat_taf.json`. Jalankan **Buat & Bandingkan**"
        " terlebih dahulu."
    )
  else:
    try:
      with open(FILE_RIWAYAT, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    except (json.JSONDecodeError, OSError):
      raw_data = []

    if not raw_data:
      st.info("File `riwayat_taf.json` masih kosong.")
    else:
      df = pd.DataFrame(raw_data)

      df["datetime_utc"] = pd.to_datetime(
          df["waktu_simpan_utc"].str.replace(" UTC", "", regex=False),
          errors="coerce",
      )
      df["tanggal"] = df["datetime_utc"].dt.date

      m1, m2, m3 = st.columns(3)
      m1.metric("Total Draf TAF", len(df))
      m2.metric("Jumlah Bandara", df["kode_icao"].nunique())
      m3.metric("Catatan Terbaru", str(df["waktu_simpan_utc"].iloc[-1]))

      st.divider()

      semua_bandara = ["Semua"] + sorted(
          df["kode_icao"].dropna().unique().tolist()
      )
      pilih_bandara = st.selectbox("Filter Bandara (ICAO):", semua_bandara)
      df_tampil = (
          df if pilih_bandara == "Semua" else df[df["kode_icao"] == pilih_bandara]
      )

      g1, g2 = st.columns(2)
      with g1:
        st.markdown("**Jumlah Draf per Bandara**")
        st.bar_chart(df_tampil["kode_icao"].value_counts())

      with g2:
        st.markdown("**Tren Pembuatan Draf Harian (UTC)**")
        st.line_chart(df_tampil.groupby("tanggal").size())

      st.divider()

      st.markdown("**Tabel Riwayat TAF**")
      kolom_tabel = [
          "waktu_simpan_utc",
          "kode_icao",
          "draf_taf_ai",
          "taf_resmi_noaa",
      ]
      df_export = df_tampil[kolom_tabel].sort_values(
          by="waktu_simpan_utc", ascending=False
      )
      st.dataframe(df_export, width="stretch", hide_index=True)

      csv_bytes = df_export.to_csv(index=False).encode("utf-8")
      st.download_button(
          label="📥 Unduh Riwayat sebagai CSV",
          data=csv_bytes,
          file_name=f"riwayat_taf_{pilih_bandara.lower()}.csv",
          mime="text/csv",
          type="primary",
      )

      st.divider()
      st.subheader(
          "📈 Grafik Verifikasi: TAF AI vs TAF Resmi vs METAR/SPECI (24 Jam)"
      )

      if pilih_bandara == "Semua":
        st.info(
            "Pilih satu bandara spesifik pada dropdown **Filter Bandara"
            " (ICAO)** di atas untuk menampilkan grafik perbandingan."
        )
      else:
        terakhir = df_tampil.sort_values(
            by="waktu_simpan_utc", ascending=False
        ).iloc[0]
        taf_ai_str = terakhir["draf_taf_ai"]
        taf_resmi_str = terakhir["taf_resmi_noaa"]

        param_ai = ekstrak_parameter_utama(
            re.split(r"\b(BECMG|TEMPO|PROB\d{2})\b", taf_ai_str)[0]
        )
        param_resmi = ekstrak_parameter_utama(
            re.split(r"\b(BECMG|TEMPO|PROB\d{2})\b", taf_resmi_str)[0]
        )
        st.caption(
            f"TAF AI terbaca: {param_ai} | TAF Resmi terbaca: {param_resmi}"
        )

        with st.spinner(
            f"Memuat grafik METAR/SPECI 24 jam untuk {pilih_bandara}..."
        ):
          try:
            res_m = requests.get(
                f"https://aviationweather.gov/api/data/metar?ids={pilih_bandara}&hours=24&format=json",
                timeout=10,
            )
            res_m.raise_for_status()
            data_metar = res_m.json()
          except requests.exceptions.RequestException as e:
            data_metar = []
            st.error(f"Gagal memuat METAR/SPECI: {e}")

        if not data_metar:
          st.warning(f"Belum ada data METAR/SPECI 24 jam untuk {pilih_bandara}.")
        else:
          baris_grafik = []
          for m in data_metar:
            raw = m.get("rawOb", "")
            obs = ekstrak_parameter_utama(raw)
            waktu_obs = m.get("reportTime", "")
            baris_grafik.append({
                "Waktu UTC": pd.to_datetime(waktu_obs, errors="coerce"),
                "METAR_Kec_KT": obs["kec"],
                "TAF_AI_Kec_KT": param_ai["kec"],
                "TAF_Resmi_Kec_KT": param_resmi["kec"],
                "METAR_Vis_m": obs["vis"],
                "TAF_AI_Vis_m": param_ai["vis"],
                "TAF_Resmi_Vis_m": param_resmi["vis"],
                "METAR_Arah_deg": obs["arah"],
                "TAF_AI_Arah_deg": param_ai["arah"],
                "TAF_Resmi_Arah_deg": param_resmi["arah"],
            })

          df_grafik = (
              pd.DataFrame(baris_grafik)
              .dropna(subset=["Waktu UTC"])
              .sort_values("Waktu UTC")
              .set_index("Waktu UTC")
          )

          c1, c2 = st.columns(2)
          with c1:
            st.markdown("**Perbandingan Kecepatan Angin (KT)**")
            st.line_chart(
                df_grafik[["METAR_Kec_KT", "TAF_AI_Kec_KT", "TAF_Resmi_Kec_KT"]]
            )
          with c2:
            st.markdown("**Perbandingan Jarak Pandang / Visibility (m)**")
            st.line_chart(
                df_grafik[["METAR_Vis_m", "TAF_AI_Vis_m", "TAF_Resmi_Vis_m"]]
            )

          st.markdown("**Perbandingan Arah Angin (°)**")
          st.line_chart(
              df_grafik[
                  ["METAR_Arah_deg", "TAF_AI_Arah_deg", "TAF_Resmi_Arah_deg"]
              ]
          )
