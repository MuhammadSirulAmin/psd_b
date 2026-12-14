
from functools import lru_cache
from pathlib import Path
from io import StringIO

import folium
import numpy as np
import pandas as pd
import rasterio

from branca.element import MacroElement, Template
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from rasterio.transform import rowcol
from rasterio.warp import transform

from peta_interaktif import (
    CLASSES,
    MAP_VIEWS,
    build_landcover_map,
    prepare_landcover_layers,
)


# =========================================================
# 1. KONFIGURASI
# =========================================================

ROOT = Path(__file__).resolve().parent

RASTER = ROOT / "results" / "classification" / "land_cover_baseline.tif"
SENTINEL_BANDS_DIR = ROOT / "data" / "mosaic"
SAMPLE_DIR = ROOT / "labels_clean"

SCL_CANDIDATE = SENTINEL_BANDS_DIR / "SCL_20m_mosaic.tif"
SCL_PATH = SCL_CANDIDATE if SCL_CANDIDATE.is_file() else None

app = FastAPI(
    title="Peta Klasifikasi Tutupan Lahan",
    description="API visualisasi hasil klasifikasi tutupan lahan Sentinel-2.",
    version="1.0.0",
)


# =========================================================
# 2. VALIDASI ASET DAN PERSIAPAN DATA
# =========================================================

def validate_assets():
    required_files = [
        RASTER,
        ROOT / "results" / "classification" / "sentinel_rgb_preview.png",
        SAMPLE_DIR / "build_up.geojson",
        SAMPLE_DIR / "farm land.geojson",
        SAMPLE_DIR / "forest.geojson",
        SAMPLE_DIR / "mangrove.geojson",
        SAMPLE_DIR / "water body.geojson",
    ]

    missing = [str(path) for path in required_files if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Aset aplikasi tidak ditemukan: " + ", ".join(missing)
        )


@lru_cache(maxsize=1)
def get_raster_metadata():
    with rasterio.open(RASTER) as src:
        return {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
            "bounds": src.bounds,
        }


@lru_cache(maxsize=1)
def get_map_layers():
    return prepare_landcover_layers(
        RASTER,
        SCL_PATH,
    )


# =========================================================
# 3. PERHITUNGAN STATISTIK
# =========================================================

@lru_cache(maxsize=1)
def calculate_statistics():
    pixel_counts = {code: 0 for code in CLASSES}
    nodata_count = 0

    with rasterio.open(RASTER) as src:
        pixel_area_m2 = abs(src.transform.a * src.transform.e)
        pixel_area_ha = pixel_area_m2 / 10000

        scl_src = (
            rasterio.open(SCL_PATH)
            if SCL_PATH is not None
            else None
        )

        try:
            for _, window in src.block_windows(1):
                data = src.read(1, window=window)

                if scl_src is not None:
                    scl = scl_src.read(1, window=window)

                    data[(data == 5) & (scl != 6)] = 0
                    data[scl == 6] = 5

                nodata_count += int(np.count_nonzero(data == 0))

                values, counts = np.unique(
                    data,
                    return_counts=True,
                )

                for value, count in zip(values, counts):
                    value = int(value)

                    if value in pixel_counts:
                        pixel_counts[value] += int(count)

        finally:
            if scl_src is not None:
                scl_src.close()

    total_valid = sum(pixel_counts.values())
    rows = []

    for code, info in CLASSES.items():
        count = pixel_counts[code]

        rows.append({
            "Kode": code,
            "Kelas": info["name"],
            "Jumlah piksel": count,
            "Luas (ha)": count * pixel_area_ha,
            "Persentase (%)": (
                count / total_valid * 100
                if total_valid else 0
            ),
            "Warna": info["color"],
        })

    stats = pd.DataFrame(rows)

    return {
        "stats": stats,
        "nodata_count": nodata_count,
        "total_valid": total_valid,
        "pixel_area_ha": pixel_area_ha,
    }


# =========================================================
# 4. HALAMAN UTAMA
# =========================================================

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="id">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Peta Klasifikasi Tutupan Lahan</title>

        <style>
            body {
                margin: 0;
                padding: 24px;
                background: #f4f6f9;
                color: #202938;
                font-family: Arial, sans-serif;
            }

            .container {
                max-width: 1400px;
                margin: auto;
            }

            .card {
                background: white;
                border-radius: 10px;
                padding: 20px;
                margin-bottom: 18px;
                box-shadow: 0 2px 8px rgba(0,0,0,.06);
            }

            .metrics {
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 12px;
            }

            .metric {
                background: #f7f9fc;
                padding: 16px;
                border-radius: 8px;
            }

            .metric strong {
                display: block;
                font-size: 22px;
                margin-top: 8px;
            }

            .controls {
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                align-items: center;
            }

            select, input, button {
                padding: 9px;
                margin-top: 6px;
            }

            button {
                cursor: pointer;
                border: 0;
                border-radius: 6px;
                background: #2457a7;
                color: white;
            }

            iframe {
                width: 100%;
                height: 680px;
                border: 0;
                border-radius: 8px;
            }

            table {
                width: 100%;
                border-collapse: collapse;
            }

            th, td {
                padding: 11px;
                border-bottom: 1px solid #e5e7eb;
                text-align: left;
            }

            th {
                background: #f7f9fc;
            }

            .bar {
                height: 12px;
                border-radius: 5px;
                margin-top: 5px;
            }

            @media (max-width: 800px) {
                .metrics {
                    grid-template-columns: repeat(2, 1fr);
                }
            }

            @media (max-width: 480px) {
                body {
                    padding: 10px;
                }

                .metrics {
                    grid-template-columns: 1fr;
                }
            }
        </style>
    </head>

    <body>
    <div class="container">

        <div class="card">
            <h1>🌍 Peta Klasifikasi Tutupan Lahan</h1>
            <p>Sentinel-2 | Random Forest | Resolusi 20 meter</p>

            <p>
                Analisis ini menyediakan informasi awal sebaran tutupan
                lahan untuk pemantauan lingkungan dan diskusi perencanaan
                wilayah Jawa Timur. Peta bersifat tematik dan eksploratif,
                bukan peta legal atau pengganti verifikasi lapangan.
            </p>

            <p>
                Raster yang ditampilkan merupakan hasil klasifikasi
                Random Forest baseline.
            </p>
        </div>

        <div class="card">
            <h2>Statistik Tutupan Lahan</h2>

            <div class="metrics">
                <div class="metric">
                    Luas terklasifikasi
                    <strong id="total-area">Memuat...</strong>
                </div>

                <div class="metric">
                    Total piksel kelas
                    <strong id="total-pixels">Memuat...</strong>
                </div>

                <div class="metric">
                    Luas per piksel
                    <strong id="pixel-area">Memuat...</strong>
                </div>

                <div class="metric">
                    Piksel NoData
                    <strong id="nodata">Memuat...</strong>
                </div>
            </div>
        </div>

        <div class="card">
            <h2>Distribusi Kelas</h2>

            <div style="overflow-x:auto">
                <table>
                    <thead>
                        <tr>
                            <th>Kelas</th>
                            <th>Jumlah piksel</th>
                            <th>Luas (ha)</th>
                            <th>Persentase</th>
                        </tr>
                    </thead>
                    <tbody id="statistics-table">
                        <tr><td colspan="4">Memuat data...</td></tr>
                    </tbody>
                </table>
            </div>

            <p>
                <a href="/api/statistics.csv">
                    Unduh statistik CSV
                </a>
            </p>
        </div>

        <div class="card">
            <h2>Pengaturan Peta</h2>

            <div class="controls">
                <label>
                    Cakupan wilayah<br>
                    <select id="region">
                        <option>Jawa Timur</option>
                        <option>Pulau Jawa</option>
                        <option>Indonesia</option>
                    </select>
                </label>

                <label>
                    Transparansi klasifikasi<br>
                    <input
                        type="range"
                        id="opacity"
                        min="0.1"
                        max="1"
                        step="0.05"
                        value="0.65"
                    >
                    <span id="opacity-value">0.65</span>
                </label>

                <button onclick="updateMap()">
                    Terapkan Pengaturan
                </button>
            </div>
        </div>

        <div class="card">
            <h2>Peta Interaktif</h2>
            <p>
                Pilih basemap, aktifkan layer klasifikasi atau sampel,
                kemudian klik lokasi untuk melihat informasi kelas.
            </p>

            <iframe id="map-frame" src="/map"></iframe>

            <div id="location-info">
                <p>Klik peta untuk melihat informasi lokasi.</p>
            </div>
        </div>

        <div class="card">
            <p>
                Statistik luas dihitung dari jumlah piksel raster
                hasil klasifikasi. Piksel berkode 0 dihitung sebagai NoData.
            </p>
        </div>

    </div>

    <script>
        const numberFormat = new Intl.NumberFormat("id-ID", {
            maximumFractionDigits: 2
        });

        async function loadStatistics() {
            const response = await fetch("/api/statistics");

            if (!response.ok) {
                throw new Error("Gagal memuat statistik.");
            }

            const data = await response.json();

            document.getElementById("total-area").textContent =
                numberFormat.format(data.total_area_ha) + " ha";

            document.getElementById("total-pixels").textContent =
                numberFormat.format(data.total_valid);

            document.getElementById("pixel-area").textContent =
                data.pixel_area_ha.toFixed(4) + " ha";

            document.getElementById("nodata").textContent =
                numberFormat.format(data.nodata_count);

            const tbody = document.getElementById("statistics-table");
            tbody.innerHTML = "";

            data.classes.forEach(item => {
                const row = document.createElement("tr");

                row.innerHTML = `
                    <td>
                        <span style="
                            display:inline-block;
                            width:12px;
                            height:12px;
                            background:${item.color};
                            margin-right:7px;
                        "></span>
                        ${item.name}
                    </td>
                    <td>${numberFormat.format(item.pixel_count)}</td>
                    <td>${numberFormat.format(item.area_ha)}</td>
                    <td>
                        ${item.percentage.toFixed(2)}%
                        <div class="bar" style="
                            width:${item.percentage}%;
                            background:${item.color};
                        "></div>
                    </td>
                `;

                tbody.appendChild(row);
            });
        }

        function updateMap() {
            const region = document.getElementById("region").value;
            const opacity = document.getElementById("opacity").value;

            document.getElementById("map-frame").src =
                `/map?region=${encodeURIComponent(region)}&opacity=${opacity}`;
        }

        document.getElementById("opacity").addEventListener(
            "input",
            function() {
                document.getElementById("opacity-value").textContent =
                    Number(this.value).toFixed(2);
            }
        );

        loadStatistics().catch(error => {
            document.getElementById("statistics-table").innerHTML =
                `<tr><td colspan="4">${error.message}</td></tr>`;
        });
    </script>

    </body>
    </html>
    """


# =========================================================
# 5. API STATISTIK
# =========================================================

@app.get("/api/statistics")
def statistics():
    result = calculate_statistics()
    stats = result["stats"]

    return {
        "total_area_ha": float(stats["Luas (ha)"].sum()),
        "total_valid": result["total_valid"],
        "pixel_area_ha": result["pixel_area_ha"],
        "nodata_count": result["nodata_count"],
        "scl_available": SCL_PATH is not None,
        "classes": [
            {
                "code": int(row["Kode"]),
                "name": row["Kelas"],
                "pixel_count": int(row["Jumlah piksel"]),
                "area_ha": float(row["Luas (ha)"]),
                "percentage": float(row["Persentase (%)"]),
                "color": row["Warna"],
            }
            for _, row in stats.iterrows()
        ],
    }


@app.get("/api/statistics.csv")
def statistics_csv():
    stats = calculate_statistics()["stats"]

    output = StringIO()

    stats[
        [
            "Kode",
            "Kelas",
            "Jumlah piksel",
            "Luas (ha)",
            "Persentase (%)",
        ]
    ].to_csv(output, index=False)

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=statistik_tutupan_lahan.csv"
        },
    )


# =========================================================
# 6. PETA FOLIUM
# =========================================================

@app.get("/map", response_class=HTMLResponse)
def map_view(
    region: str = Query(default="Jawa Timur"),
    opacity: float = Query(default=0.65, ge=0.1, le=1.0),
):
    if region not in MAP_VIEWS:
        raise HTTPException(
            status_code=400,
            detail="Wilayah peta tidak dikenal.",
        )

    try:
        landcover, sentinel_rgba, sentinel_bounds = get_map_layers()

        map_object = build_landcover_map(
            landcover,
            sentinel_bounds,
            MAP_VIEWS[region],
            sentinel_rgba,
            class_opacity=opacity,
            sample_geojson_dir=SAMPLE_DIR,
        )

        # Render inisialisasi peta terlebih dahulu.
        root = map_object.get_root()
        root.render()

        # Tambahkan handler setelah script inisialisasi peta.
        map_name = map_object.get_name()

        click_script = f"""
        {map_name}.on("click", async function(event) {{
            const lat = event.latlng.lat;
            const lon = event.latlng.lng;

            try {{
                const response = await fetch(
                    `/api/identify?lat=${{lat}}&lon=${{lon}}`
                );

                if (!response.ok) {{
                    throw new Error("Gagal mengambil informasi lokasi.");
                }}

                const data = await response.json();

                let content =
                    `<b>Lintang:</b> ${{lat.toFixed(6)}}<br>` +
                    `<b>Bujur:</b> ${{lon.toFixed(6)}}<br>`;

                if (data.class_name) {{
                    content +=
                        `<b>Kelas:</b> ${{data.class_name}}<br>` +
                        `<b>Kode:</b> ${{data.class_code}}<br>` +
                        `<b>Luas kelas:</b> ${{data.class_area_ha.toLocaleString("id-ID")}} ha`;
                }} else {{
                    content += `<b>Informasi:</b> ${{data.message}}`;
                }}

                L.popup()
                    .setLatLng(event.latlng)
                    .setContent(content)
                    .openOn({map_name});

            }} catch (error) {{
                console.error("Identifikasi lokasi gagal:", error);
            }}
        }});
        """

        root.script.add_child(
            folium.Element(click_script),
            name="map_click_handler",
        )

        return HTMLResponse(
            content=root.render()
        )

    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )


# =========================================================
# 7. IDENTIFIKASI KELAS BERDASARKAN KOORDINAT
# =========================================================

@app.get("/api/identify")
def identify_location(
    lat: float,
    lon: float,
):
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise HTTPException(
            status_code=400,
            detail="Koordinat tidak valid.",
        )

    metadata = get_raster_metadata()

    xs, ys = transform(
        "EPSG:4326",
        metadata["crs"],
        [lon],
        [lat],
    )

    row, col = rowcol(
        metadata["transform"],
        xs[0],
        ys[0],
    )

    if not (
        0 <= row < metadata["height"]
        and 0 <= col < metadata["width"]
    ):
        return {
            "message": "Titik berada di luar cakupan raster.",
            "class_name": None,
        }

    with rasterio.open(RASTER) as src:
        value = int(
            src.read(
                1,
                window=((row, row + 1), (col, col + 1)),
            )[0, 0]
        )

    # Koreksi air hanya jika SCL tersedia.
    if SCL_PATH is not None:
        with rasterio.open(SCL_PATH) as scl_src:
            scl_value = int(
                scl_src.read(
                    1,
                    window=((row, row + 1), (col, col + 1)),
                )[0, 0]
            )

        if scl_value == 6:
            value = 5
        elif value == 5:
            value = 0

    if value not in CLASSES:
        return {
            "message": "Piksel termasuk NoData atau tidak memiliki prediksi.",
            "class_name": None,
        }

    stats = calculate_statistics()["stats"]
    class_info = stats.loc[stats["Kode"] == value].iloc[0]

    return {
        "class_code": value,
        "class_name": CLASSES[value]["name"],
        "class_area_ha": float(class_info["Luas (ha)"]),
        "latitude": lat,
        "longitude": lon,
    }


# =========================================================
# 8. HEALTH CHECK
# =========================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "application": "Land Cover Classification",
        "raster_exists": RASTER.is_file(),
        "scl_available": SCL_PATH is not None,
    }


# =========================================================
# 9. STARTUP VALIDATION
# =========================================================

@app.on_event("startup")
def startup_event():
    validate_assets()
    get_raster_metadata()
