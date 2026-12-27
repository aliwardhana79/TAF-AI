from datetime import datetime, timezone
import json
import os
import re
import time

from google import genai
from google.genai import types
from google.genai.errors import ServerError
import requests

FILE_RIWAYAT = "riwayat_taf.json"

# Pilih bandara yang ingin direkam otomatis setiap 6 jam (bisa ditambah sesuai kebutuhan)
BANDARA_TARGET = ["WIII", "WARR", "WADD", "WAAA", "WIMM"]


def format_vis_icao(vis_meter: float) -> str:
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


def konversi_wmo_ke_icao(kode_wmo: int) -> tuple[str, bool]:
  peta_wmo = {
      0: ("", False),
      1: ("", False),
      2: ("", False),
      3: ("", False),
      45: ("FG", False),
      48: ("FZFG", False),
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


def ambil_metar_taf(kode_icao: str) -> tuple[str, str, float, float]:
  kode = kode_icao.upper().strip()
  res_m = requests.get(
      f"https://aviationweather.gov/api/data/metar?ids={kode}&format=json",
      timeout=15,
  )
  res_t = requests.get(
      f"https://aviationweather.gov/api/data/taf?ids={kode}", timeout=15
  )
  res_m.raise_for_status()
  res_t.raise_for_status()

  data = res_m.json()
  if not data:
    return "", "", None, None

  info = data[0]
  return (
      info.get("rawOb", ""),
      res_t.text.strip(),
      info.get("lat"),
      info.get("lon"),
  )


def ambil_prediksi_open_meteo(lat: float, lon: float) -> str:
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
  res = requests.get(
      "https://api.open-meteo.com/v1/forecast", params=params, timeout=20
  )
  res.raise_for_status()
  hourly = res.json().get("hourly", {})
  times = hourly.get("time", [])

  baris = [
      "WAKTU_UTC | ECMWF_9km (ANGIN VIS WX AWAN CAPE) | GFS (ANGIN VIS WX AWAN"
      " CAPE) | ICON_13km (ANGIN VIS WX AWAN CAPE)"
  ]
  for i in range(len(times)):
    waktu = times[i].replace("T", " ")

    def ekstrak(suffix: str) -> str:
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
      if cape_val >= 1000 and wx:
        is_cb = True
      awan = format_awan_icao(
          hourly.get(f"cloud_cover_low_{suffix}", [None] * len(times))[i],
          is_cb=is_cb,
      )
      return f"{angin} {vis} {wx or '-'} {awan} CAPE:{cape_val}"

    baris.append(
        f"{waktu} | {ekstrak('ecmwf_ifs')} | {ekstrak('gfs_seamless')} |"
        f" {ekstrak('icon_global')}"
    )
  return "\n".join(baris)


def buat_draf_taf_ai(client, taf_resmi: str, data_meteo: str) -> str:
  prompt = (
      "Susun HANYA teks sandi Draf TAF AI (tanpa penjelasan, tanpa markdown)"
      " dari data 3 model Open-Meteo berikut.\n"
      "Aturan: gunakan header waktu terbit & periode berlaku yang sama dengan"
      " TAF Resmi. "
      "Dilarang membuat BECMG angin jika arah berubah < 60° dan kecepatan < 10"
      " KT. "
      "Buat TEMPO (1-4 jam) jika minimal 2 model sepakat ada cuaca signifikan"
      " (TSRA/SHRA/RA) atau CAPE >= 1000 disertai hujan. "
      "Jika angin < 3 KT gunakan VRB.\n\n"
      f"TAF Resmi (hanya untuk header):\n{taf_resmi}\n\n"
      f"Data Open-Meteo (ECMWF_9km, GFS, ICON_13km):\n{data_meteo}"
  )
  for coba in range(1, 4):
    try:
      res = client.models.generate_content(
          model="gemini-3.5-flash-lite",
          contents=prompt,
          config=types.GenerateContentConfig(temperature=0.1),
      )
      return res.text.strip().replace("```", "").strip()
    except ServerError as e:
      if "503" in str(e) and coba < 3:
        time.sleep(coba * 4)
      else:
        raise e


def simpan_riwayat(entri: dict):
  riwayat = []
  if os.path.exists(FILE_RIWAYAT):
    try:
      with open(FILE_RIWAYAT, "r", encoding="utf-8") as f:
        riwayat = json.load(f)
    except (json.JSONDecodeError, OSError):
      riwayat = []

  riwayat.append(entri)
  with open(FILE_RIWAYAT, "w", encoding="utf-8") as f:
    json.dump(riwayat, f, indent=2, ensure_ascii=False)


def main():
  api_key = os.environ.get("GEMINI_API_KEY")
  if not api_key:
    raise RuntimeError("GEMINI_API_KEY belum diatur.")

  client = genai.Client(api_key=api_key)
  waktu_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

  for icao in BANDARA_TARGET:
    print(f"Memproses {icao}...")
    try:
      _, taf_resmi, lat, lon = ambil_metar_taf(icao)
      if lat is None or lon is None or not taf_resmi:
        print(f"  Lewati {icao}: data NOAA/koordinat kosong.")
        continue

      data_meteo = ambil_prediksi_open_meteo(lat, lon)
      draf_ai = buat_draf_taf_ai(client, taf_resmi, data_meteo)

      simpan_riwayat({
          "kode_icao": icao,
          "waktu_simpan_utc": waktu_utc,
          "draf_taf_ai": draf_ai,
          "taf_resmi_noaa": taf_resmi,
      })
      print(f"  Selesai menyimpan {icao}.")
      time.sleep(2)  # Jeda aman antar bandara
    except Exception as e:
      print(f"  Gagal pada {icao}: {e}")


if __name__ == "__main__":
  main()

