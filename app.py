import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import pydeck as pdk
from scipy.signal import butter, filtfilt, find_peaks, welch


st.set_page_config(page_title="Päivän liikunta", layout="centered")

#Oletusparametrit
BANDPASS_LOW_HZ = 0.7
BANDPASS_HIGH_HZ = 5.0
STEP_BAND_LOW_HZ = 0.8
STEP_BAND_HIGH_HZ = 3.5
PSD_SEARCH_LOW_HZ = 0.8
PSD_SEARCH_HIGH_HZ = 4.0

PEAK_PROM = 0.25
MIN_PEAK_DIST_S = 0.35

MAX_JUMP_M = 50  #GPS-hyppyjen suodatus

def find_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in cols:
            return cols[cand.lower()]
    for c in df.columns:
        cl = c.lower()
        if any(cand.lower() in cl for cand in candidates):
            return c
    return None


def normalize_time_seconds(df, time_col):
    t = df[time_col].astype(float).to_numpy()
    if np.nanmedian(t) > 1e12:
        t = t / 1e9
    elif np.nanmedian(t) > 1e9:
        t = t / 1e3
    return t - np.nanmin(t)


def estimate_fs(t):
    dt = np.diff(t)
    dt = dt[np.isfinite(dt)]
    dt = dt[dt > 0]
    return 1.0 / np.median(dt) if len(dt) else None


def bandpass_filter(x, fs, low=BANDPASS_LOW_HZ, high=BANDPASS_HIGH_HZ, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low / nyq, high / nyq], btype="bandpass")
    return filtfilt(b, a, x)


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = (np.sin(dphi / 2) ** 2) + np.cos(phi1) * np.cos(phi2) * (np.sin(dl / 2) ** 2)
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def choose_best_component(signals, fs):
    #Valitaan komponentti, jossa on eniten energiaa kävely/juoksu-kaistalla (STEP_BAND_LOW_HZ–STEP_BAND_HIGH_HZ)
    def band_power(sig):
        f, Pxx = welch(sig, fs=fs, nperseg=min(2048, len(sig)))
        m = (f >= STEP_BAND_LOW_HZ) & (f <= STEP_BAND_HIGH_HZ)
        return float(np.trapezoid(Pxx[m], f[m])) if np.any(m) else 0.0

    powers = {k: band_power(v) for k, v in signals.items()}
    return max(powers, key=powers.get)



#Hyppyfiltteröity segmenttirakennin karttaa ja matkaa varten
def build_segments_without_jumps(gps_df, max_jump_m=MAX_JUMP_M):
    """Palauttaa (segments_df, first_point_dict, last_point_dict, first_time_s, last_time_s).

    Suodattaa pois epärealistiset GPS-hypyt (liian pitkä etäisyys peräkkäisten pisteiden välillä).
    Käytetään sekä kartan piirtämiseen että matkan laskemisen tukena.
    """
    gps_df = gps_df.dropna().sort_values("t_s").copy()

    #Poistetaan peräkkäiset identtiset pisteet
    gps_df["lat2"] = gps_df["lat"].round(6)
    gps_df["lon2"] = gps_df["lon"].round(6)
    gps_df = gps_df.loc[
        (gps_df["lat2"].shift() != gps_df["lat2"])
        | (gps_df["lon2"].shift() != gps_df["lon2"])
    ].drop(columns=["lat2", "lon2"])

    if len(gps_df) < 2:
        return pd.DataFrame(), None, None, None, None

    segs = []
    first_valid_idx = None
    last_valid_idx = None

    for i in range(1, len(gps_df)):
        d = haversine_m(
            gps_df["lat"].iloc[i - 1],
            gps_df["lon"].iloc[i - 1],
            gps_df["lat"].iloc[i],
            gps_df["lon"].iloc[i],
        )

        # piirretään viiva vain jos pisteiden väli on realistinen
        if d <= max_jump_m:
            segs.append(
                {
                    "from_lat": float(gps_df["lat"].iloc[i - 1]),
                    "from_lon": float(gps_df["lon"].iloc[i - 1]),
                    "to_lat": float(gps_df["lat"].iloc[i]),
                    "to_lon": float(gps_df["lon"].iloc[i]),
                }
            )

            # Ensimmäinen validi segmentti määrittää oikean alkupisteen
            if first_valid_idx is None:
                first_valid_idx = i - 1

            # Päivitä viimeisin validi piste aina segmentin kohdepisteeksi
            last_valid_idx = i

    segments = pd.DataFrame(segs)
    if segments.empty or first_valid_idx is None or last_valid_idx is None:
        return pd.DataFrame(), None, None, None, None

    first_pt = {
        "lat": float(gps_df["lat"].iloc[first_valid_idx]),
        "lon": float(gps_df["lon"].iloc[first_valid_idx]),
    }
    last_pt = {
        "lat": float(gps_df["lat"].iloc[last_valid_idx]),
        "lon": float(gps_df["lon"].iloc[last_valid_idx]),
    }

    first_time_s = float(gps_df["t_s"].iloc[first_valid_idx])
    last_time_s = float(gps_df["t_s"].iloc[last_valid_idx])

    return segments, first_pt, last_pt, first_time_s, last_time_s


def route_map(gps_df):
    """Piirtää reitin kartalle (GPS) ja merkitsee alun ja lopun.

    Käyttää samaa hyppyfiltteriä kuin matkan laskenta (MAX_JUMP_M), jotta kartta ja luvut ovat linjassa.
    """
    segments, first_pt, last_pt, _, _ = build_segments_without_jumps(gps_df, max_jump_m=MAX_JUMP_M)

    if segments.empty or first_pt is None or last_pt is None:
        st.warning("GPS-pisteitä liian vähän tai GPS hyppii liikaa reitin piirtämiseen.")
        return

    line_layer = pdk.Layer(
        "LineLayer",
        data=segments,
        get_source_position=["from_lon", "from_lat"],
        get_target_position=["to_lon", "to_lat"],
        get_width=6,
        get_color=[0, 120, 255],
    )

    start_layer = pdk.Layer(
        "ScatterplotLayer",
        data=[first_pt],
        get_position=["lon", "lat"],
        get_radius=25,
        get_fill_color=[0, 255, 0, 200],
        pickable=True,
    )

    end_layer = pdk.Layer(
        "ScatterplotLayer",
        data=[last_pt],
        get_position=["lon", "lat"],
        get_radius=25,
        get_fill_color=[255, 0, 0, 200],
        pickable=True,
    )

    # Keskitys reitin pisteiden keskiarvolla
    mid_lat = float(np.mean(np.r_[segments["from_lat"].values, segments["to_lat"].values]))
    mid_lon = float(np.mean(np.r_[segments["from_lon"].values, segments["to_lon"].values]))

    view = pdk.ViewState(latitude=mid_lat, longitude=mid_lon, zoom=15)

    st.pydeck_chart(
        pdk.Deck(
            layers=[line_layer, start_layer, end_layer],
            initial_view_state=view,
            tooltip={"text": "Vihreä = alku, Punainen = loppu"},
        )
    )


# SOVELLUS
st.title("Päivän liikunta")

acc_file = st.file_uploader("Lataa Accelerometer.csv", type=["csv"])
loc_file = st.file_uploader("Lataa Location.csv", type=["csv"])

if acc_file is None or loc_file is None:
    st.stop()


#DATAKÄSITTELY
acc = pd.read_csv(acc_file)
loc = pd.read_csv(loc_file)

acc_time = find_col(acc, ["time", "timestamp", "t"])
ax = find_col(acc, ["x"])
ay = find_col(acc, ["y"])
az = find_col(acc, ["z"])

loc_time = find_col(loc, ["time", "timestamp", "t"])
lat_col = find_col(loc, ["latitude", "lat"])
lon_col = find_col(loc, ["longitude", "lon", "lng"])

missing = []
for name, col in [
    ("acc time", acc_time),
    ("acc x", ax),
    ("acc y", ay),
    ("acc z", az),
    ("loc time", loc_time),
    ("lat", lat_col),
    ("lon", lon_col),
]:
    if col is None:
        missing.append(name)

if missing:
    st.error(f"Puuttuvia sarakkeita: {missing}")
    st.write("Accelerometer columns:", list(acc.columns))
    st.write("Location columns:", list(loc.columns))
    st.stop()

acc["t_s"] = normalize_time_seconds(acc, acc_time)
loc["t_s"] = normalize_time_seconds(loc, loc_time)

t_acc = acc["t_s"].to_numpy()
fs = estimate_fs(t_acc)
if fs is None:
    st.error("Näytteenottotaajuuden arviointi epäonnistui (aikaleimat).")
    st.stop()

x = acc[ax].astype(float).to_numpy()
y = acc[ay].astype(float).to_numpy()
z = acc[az].astype(float).to_numpy()

signals = {
    "X": x,
    "Y": y,
    "Z": z,
    "Magnitude": np.sqrt(x**2 + y**2 + z**2),
}

chosen = choose_best_component(signals, fs)
raw = signals[chosen]
filt = bandpass_filter(raw, fs)

#Askelten laskenta suodatetusta signaalista
min_dist_samples = int(max(1, round(MIN_PEAK_DIST_S * fs)))

peaks, _ = find_peaks(filt, prominence=PEAK_PROM, distance=min_dist_samples)
steps_filtered = int(len(peaks))

#Fourier-analyysi dominantin taajuuden löytämiseksi
filt_psd = filt - np.mean(filt)

nperseg = min(2048, len(filt_psd))
f, Pxx = welch(filt_psd, fs=fs, nperseg=nperseg, noverlap=nperseg // 2)

band = (f >= PSD_SEARCH_LOW_HZ) & (f <= PSD_SEARCH_HIGH_HZ)
f_dom = float(f[band][np.argmax(Pxx[band])]) if np.any(band) else float("nan")

duration_s = float(t_acc[-1] - t_acc[0]) if len(t_acc) > 1 else float("nan")
steps_fft = (
    int(round(f_dom * duration_s))
    if np.isfinite(f_dom) and np.isfinite(duration_s)
    else 0
)


#GPS-analyysi: matka, keskinopeus, askelpituus
gps = loc[[lat_col, lon_col, "t_s"]].copy()
gps.columns = ["lat", "lon", "t_s"]
gps = gps.dropna().sort_values("t_s")

#Suodatettu matka ja keskinopeus
segments_gps, _, _, first_time_s, last_time_s = build_segments_without_jumps(gps, max_jump_m=MAX_JUMP_M)
if segments_gps.empty or first_time_s is None or last_time_s is None:
    dist_m = float("nan")
    total_time_s = float("nan")
else:
    lat1 = segments_gps["from_lat"].to_numpy()
    lon1 = segments_gps["from_lon"].to_numpy()
    lat2 = segments_gps["to_lat"].to_numpy()
    lon2 = segments_gps["to_lon"].to_numpy()
    dist_m = float(np.nansum(haversine_m(lat1, lon1, lat2, lon2)))
    total_time_s = float(last_time_s - first_time_s)

avg_speed_mps = (
    (dist_m / total_time_s)
    if np.isfinite(dist_m) and np.isfinite(total_time_s) and total_time_s > 0
    else float("nan")
)

#Suodattamaton matka (vertailua varten)
lat = gps["lat"].to_numpy()
lon = gps["lon"].to_numpy()
unfiltered_dist_m = 0.0
for i in range(1, len(gps)):
    unfiltered_dist_m += float(haversine_m(lat[i - 1], lon[i - 1], lat[i], lon[i]))

step_len_m = (dist_m / steps_filtered) if steps_filtered > 0 and np.isfinite(dist_m) else float("nan")
unfiltered_step_len_m = (
    (unfiltered_dist_m / steps_filtered)
    if steps_filtered > 0 and np.isfinite(unfiltered_dist_m)
    else float("nan")
)

#TULOKSET
st.markdown(
    f"""
**Analyysiin on valittu komponentti:** {chosen}, Valinta tehtiin automaattisesti energiakriteerillä, 
tässä mittauksessa se osui Y-akseliin, mikä on järkevää koska puhelin oli pystyasennossa.
*(sisältää eniten askelrytmiä 0.8-3.5 Hz taajuuskaistalla)*

- Askelmäärä laskettuna suodatuksen avulla: **{steps_filtered}** askelta  
- Askelmäärä laskettuna Fourier-analyysin avulla: **{steps_fft}** askelta  
- Dominantti askeltaajuus: **{f_dom:.2f} Hz**
- Keskinopeus: **{avg_speed_mps:.2f} m/s** ({avg_speed_mps*3.6:.1f} km/h)
- Kokonaismatka: **{dist_m/1000:.2f} km**  
- Askelpituus: **{step_len_m*100:.0f} cm**  
"""
)

st.divider()


# KUVA: suodatettu signaali ja askeleet
st.header(f"Suodatettu kiihtyvyysdatan {chosen.lower()}-komponentti")

fig1 = plt.figure()
plt.plot(t_acc, filt, linewidth=1, label='Suodatettu signaali')
plt.plot(t_acc[peaks], filt[peaks], "rx", markersize=8, label='Havaitut askeleet')
plt.xlabel("Aika (s)")
plt.ylabel("Suodatettu kiihtyvyys (m/s²)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig1)

#KUVA: tehospektri
st.header("Tehospektri")

fig2 = plt.figure()
plt.plot(f, Pxx, label='Tehospektri')
if np.isfinite(f_dom):
    plt.axvline(f_dom, color='red', linestyle='--', linewidth=2, 
                label=f'Dominantti taajuus: {f_dom:.2f} Hz')
    plt.legend()
plt.xlim(0, 6)
plt.xlabel("Taajuus (Hz)")
plt.ylabel("Teho (tehospektritiheys)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig2)


#KARTTA: reitti
st.header("Karttakuva")
route_map(gps)


st.markdown(
    f"""
### Menetelmän kuvaus

**Kiihtyvyysanalyysi:**
Kiihtyvyysdatasta valittiin automaattisesti {chosen}-komponentti, koska siinä askelrytmi näkyi selkeimmin.
Askelrytmi näkyy tehospektrissä selkeänä tehon kasvuna taajuusalueella noin 0.8–2.8 Hz, mikä voisi vastata kävelyn ja kevyen juoksun tyypillisiä askeltaajuuksia.
Analyysissä käytettiin varmuuden vuoksi hieman laajempaa {STEP_BAND_LOW_HZ}–{STEP_BAND_HIGH_HZ} Hz taajuuskaistaa.
Signaali suodatettiin kaistanpäästösuodattimella ({BANDPASS_LOW_HZ}–{BANDPASS_HIGH_HZ} Hz) poistamaan kohinaa ja korostamaan askelrytmiä.

**Askelmäärän määritys:**
1. **Suodatusmenetelmä:** Etsittiin signaalin huiput (prominence > {PEAK_PROM}, 
   min. etäisyys {MIN_PEAK_DIST_S} s) -> {steps_filtered} askelta
2. **Fourier-menetelmä:** Määritettiin dominantti askeltaajuus ({f_dom:.2f} Hz) 
   tehospektristä -> {steps_fft} askelta

**GPS-analyysi:**
Kuljettu matka laskettiin Haversine-kaavalla peräkkäisten GPS-pisteiden välillä. 
Alkuperäinen data näytti matkan melkein tuplana, joten epärealistiset hyppelyt (> {MAX_JUMP_M} m) suodatettiin pois. Keskinopeus ja askelpituus laskettiin suodatetun matkan ja vastaavan (validin) ajan perusteella, jotta kartta ja luvut ovat linjassa.

**Tulosten tulkinta:**
Askelpituus ({step_len_m*100:.0f} cm) on {"oletuksellisesti juoksulle" if step_len_m > 1.2 else "oletuksellisesti nopealle kävelylle" if step_len_m > 0.9 else "oletuksellisesti kävelylle"}. 
Vertailun vuoksi ilman GPS-hyppyfiltteriä matka olisi {unfiltered_dist_m/1000:.2f} km, mikä antaisi askelpituudeksi {unfiltered_step_len_m*100:.0f} cm.
Ero kahden menetelmän välillä ({abs(steps_filtered - steps_fft)} askelta) johtuu vaihtelevasta vauhdista ja mittauskohinasta.
"""
)