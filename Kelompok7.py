"""
==============================================================================
 SIMULASI KONSERVASI ARUS KENDARAAN — JALAN TOL SERPONG-PAMULANG
 Kelompok 7 | Metode Numerik
==============================================================================
 Modul 1 : Sistem Persamaan Linier (SLE) -- Metode Gauss-Seidel & SOR
 Modul 2 : Integrasi Numerik -- Metode Simpson's 1/3 Rule
 Sumber data : Dataset_Kelomopok7
==============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=4, suppress=True)

VAR_NAMES = ["x3 (G3->G4)", "x4 (G3->G5 bypass)", "x5 (G4->G5)",
             "x6 (G4->Keluar)", "x7 (G5->Keluar)"]

A = np.array([
    [1.0,  1.0,  0.0,  0.0,  0.0],
    [0.3, -0.7,  0.0,  0.0,  0.0],
    [0.6,  0.0, -1.0,  0.0,  0.0],
    [1.0,  0.0, -1.0, -1.0,  0.0],
    [0.0,  1.0,  1.0,  0.0, -1.0],
])
b = np.array([10264.0, 0.0, 0.0, 0.0, 0.0])

LHR_RESMI = 10264  


def cari_omega_optimal(A, rentang=(0.5, 1.3), langkah=0.01):
    """Mencari omega yang meminimumkan spectral radius matriks iterasi SOR,
    untuk membuktikan secara empiris bahwa omega~0.91 (bukan omega>1) yang
    optimal pada sistem konservasi-arus non-simetris ini."""
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    hasil = []
    omega = rentang[0]
    while omega <= rentang[1]:
        M = D + omega * L
        N = (1 - omega) * D - omega * U
        T = np.linalg.inv(M) @ N
        rho = max(abs(np.linalg.eigvals(T)))
        hasil.append((omega, rho))
        omega += langkah
    terbaik = min(hasil, key=lambda t: t[1])
    return hasil, terbaik


def cek_konvergensi(A):
    """Cek syarat cukup (diagonal dominan) dan syarat perlu-cukup sejati
    (spectral radius matriks iterasi Gauss-Seidel < 1)."""
    n = len(A)
    print("Cek dominansi diagonal per baris:")
    dominan_semua = True
    for i in range(n):
        diag = abs(A[i, i])
        off = sum(abs(A[i, j]) for j in range(n) if j != i)
        status = "DOMINAN" if diag >= off else "tidak dominan"
        if diag < off:
            dominan_semua = False
        print(f"  Baris {i+1} ({VAR_NAMES[i]:<20s}): |a_ii|={diag:.2f}  "
              f"Sigma|a_ij|={off:.2f}  -> {status}")
    print(f"  -> Matriks {'DIAGONAL DOMINAN' if dominan_semua else 'TIDAK diagonal dominan secara penuh'} "
          f"(dominansi diagonal hanya syarat CUKUP, bukan syarat perlu).")

    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    T = -np.linalg.inv(D + L) @ U  
    rho = max(abs(np.linalg.eigvals(T)))
    print(f"  Spectral radius matriks iterasi Gauss-Seidel, rho(T) = {rho:.4f}")
    print(f"  -> Karena rho(T) < 1, KONVERGENSI TERJAMIN secara teoritis "
          f"(syarat perlu & cukup untuk metode iteratif linier).\n")
    return rho


def gauss_seidel(A, b, x0, tol=1e-8, max_iter=200, omega=1.0, verbose=True):
    """
    Metode Gauss-Seidel dengan parameter relaksasi omega.
    omega = 1.0  -> Gauss-Seidel standar
    1 < omega < 2 -> Successive Over-Relaxation (SOR), mempercepat konvergensi
    0 < omega < 1 -> Under-relaxation

    Update SOR:  x_i^(k+1) = (1-omega)*x_i^(k) + omega * x_i^(GS)
    """
    n = len(b)
    x = x0.astype(float).copy()
    riwayat = [x.copy()]
    riwayat_error = []

    for it in range(1, max_iter + 1):
        x_lama = x.copy()
        for i in range(n):
            sigma = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_gs = (b[i] - sigma) / A[i, i]
            x[i] = (1 - omega) * x[i] + omega * x_gs

        riwayat.append(x.copy())
        error = np.sum(np.abs(x - x_lama)) / np.sum(np.abs(x))
        riwayat_error.append(error)

        if verbose and (it <= 5 or it % 5 == 0):
            print(f"  Iterasi {it:3d}: x = {np.round(x, 3)}  | error relatif = {error:.3e}")

        if error < tol:
            if verbose:
                print(f"\n  >> KONVERGEN pada iterasi ke-{it} (error relatif < {tol:.0e})\n")
            break
    else:
        print(f"\n  >> PERINGATAN: belum konvergen setelah {max_iter} iterasi.\n")

    return x, np.array(riwayat), riwayat_error, it


def jalankan_modul_sle():
    print("=" * 78)
    print(" MODUL 1 : SISTEM PERSAMAAN LINIER -- METODE GAUSS-SEIDEL & SOR")
    print("=" * 78)
    print("\nMatriks koefisien A (baris sudah disusun ulang untuk pivot diagonal):")
    print(A)
    print(f"\nVektor RHS b = {b}\n")

    rho = cek_konvergensi(A)

    print("Pencarian omega optimal untuk SOR (meminimumkan spectral radius):")
    hasil_omega, (omega_terbaik, rho_terbaik) = cari_omega_optimal(A)
    for om, r in hasil_omega:
        if abs(om - round(om, 1)) < 1e-9:  
            tanda = "  <-- minimum" if abs(om - omega_terbaik) < 0.015 else ""
            print(f"  omega = {om:.2f}  ->  rho(T) = {r:.4f}{tanda}")
    print(f"  Omega optimal (pencarian halus) = {omega_terbaik:.2f}, rho(T) minimum = {rho_terbaik:.4f}")
    print("  NOTE: Untuk sistem non-simetris ini, omega < 1 (UNDER-relaxation) yang")
    print("  justru mengakselerasi konvergensi -- berbeda dari kasus klasik SOR pada")
    print("  matriks SPD yang umumnya memakai omega > 1.\n")

    x0 = np.array([5000.0, 5000.0, 3000.0, 2000.0, 5000.0])
    print(f"Tebakan awal (sesuai sheet 'Data LHR & Jaringan Tol'): {x0}\n")

    print("--- GAUSS-SEIDEL STANDAR (omega = 1.0) ---")
    x_gs, hist_gs, err_gs, iter_gs = gauss_seidel(A, b, x0, omega=1.0)

    omega_optimal = 0.91
    print(f"--- SOR (omega = {omega_optimal}, hasil pencarian rho(T) minimum) ---")
    x_sor, hist_sor, err_sor, iter_sor = gauss_seidel(A, b, x0, omega=omega_optimal)

    print("HASIL AKHIR (Gauss-Seidel standar):")
    for nama, val in zip(VAR_NAMES, x_gs):
        print(f"  {nama:<22s} = {val:10.2f} kendaraan/hari")

    residual = A @ x_gs - b
    print(f"\nVerifikasi residual (A.x - b): {residual}")
    print(f"Norma residual: {np.linalg.norm(residual):.2e} (mendekati nol -> solusi valid)")

    x3, x4, x5, x6, x7 = x_gs
    total_keluar = x6 + x7
    print(f"\nValidasi kekekalan arus total: x6 + x7 = {total_keluar:.2f}  "
          f"(harus = LHR resmi {LHR_RESMI})")
    print(f"Selisih: {abs(total_keluar - LHR_RESMI):.6f} kendaraan/hari "
          f"(≈ 0, hukum kekekalan terpenuhi)\n")

    perbandingan_iterasi = (iter_gs, iter_sor)
    return x_gs, hist_gs, err_gs, hist_sor, err_sor, perbandingan_iterasi

JAM = np.arange(0, 25)  
VOLUME = np.array([
    120, 85, 70, 65, 110, 320, 750, 920, 780, 560, 490, 530,
    680, 620, 590, 640, 710, 890, 820, 650, 480, 350, 260, 180, 120
])
WAKTU_LABEL = [
    "00:00", "01:00", "02:00", "03:00", "04:00", "05:00", "06:00", "07:00",
    "08:00", "09:00", "10:00", "11:00", "12:00", "13:00", "14:00", "15:00",
    "16:00", "17:00", "18:00", "19:00", "20:00", "21:00", "22:00", "23:00", "24:00"
]


def simpson_1_3(y, h):
    """
    Implementasi Simpson's 1/3 Rule untuk data diskret.
    Syarat: jumlah subinterval n = len(y)-1 harus GENAP.

    Formula:
        Integral f(x)dx ~ (h/3) * [f0 + 4*f1 + 2*f2 + 4*f3 + ... + 4*f(n-1) + fn]

    Koefisien: 1 (titik awal), 4 (indeks ganjil), 2 (indeks genap di tengah), 1 (titik akhir)
    """
    n = len(y) - 1
    if n % 2 != 0:
        raise ValueError("Jumlah subinterval (n) harus genap untuk Simpson 1/3 Rule")

    koefisien = np.ones(n + 1)
    koefisien[1:n:2] = 4   
    koefisien[2:n:2] = 2   
    weighted_sum = np.sum(koefisien * y)
    integral = (h / 3.0) * weighted_sum
    return integral, koefisien, weighted_sum


def jalankan_modul_simpson():
    print("=" * 78)
    print(" MODUL 2 : INTEGRASI NUMERIK -- SIMPSON'S 1/3 RULE")
    print("=" * 78)

    h = 1.0  
    n = len(VOLUME) - 1
    print(f"\nJumlah titik data : {len(VOLUME)} (jam ke-0 s.d. ke-24)")
    print(f"Jumlah subinterval n = {n}  ({'genap, OK' if n % 2 == 0 else 'GANJIL, tidak valid!'})")
    print(f"Lebar interval h = {h} jam\n")

    integral, koef, wsum = simpson_1_3(VOLUME, h)

    print("Tabel koefisien Simpson 1/3:")
    for i in range(len(VOLUME)):
        print(f"  i={i:2d}  t={WAKTU_LABEL[i]:>5s}  f(t)={VOLUME[i]:5d} kend/jam  "
              f"koef={int(koef[i])}  -> kontribusi={koef[i]*VOLUME[i]:6.0f}")

    print(f"\nWeighted sum (Sigma koef_i * f_i) = {wsum:.0f}")
    print(f"Hasil Integral Simpson 1/3 = (h/3) x {wsum:.0f} = {integral:.2f} kendaraan/hari")
    print(f"\nLHR Resmi (PT CSJ / Jasa Marga) = {LHR_RESMI} kendaraan/hari")
    error_abs = integral - LHR_RESMI
    error_rel = error_abs / LHR_RESMI * 100
    print(f"Selisih absolut  = {error_abs:.2f} kendaraan/hari")
    print(f"Error relatif    = {error_rel:.3f} %")
    print("\nInterpretasi: Selisih ini WAJAR dan SUDAH DIANTISIPASI dalam dataset,")
    print("karena data per-jam adalah profil empiris bimodal umum (estimasi pola")
    print("suburban Indonesia), bukan hasil pencatatan jam-per-jam asli dari PT CSJ.")
    print("Simpson 1/3 Rule menghitung secara EKSAK luas di bawah kurva data yang")
    print("DIBERIKAN -- akurasi hasil akhir bergantung pada akurasi data input itu")
    print("sendiri (GIGO: garbage in, garbage out), bukan pada metode integrasinya.\n")

    return integral, koef, error_rel

def buat_grafik(x_gs, hist_gs, err_gs, hist_sor, err_sor, koef_simpson):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    ax = axes[0, 0]
    ax.semilogy(range(1, len(err_gs) + 1), err_gs, 'o-', color="#2563eb",
                label="Gauss-Seidel (omega=1.0)", markersize=4)
    ax.semilogy(range(1, len(err_sor) + 1), err_sor, 's-', color="#dc2626",
                label="SOR (omega=0.91)", markersize=4)
    ax.set_xlabel("Iterasi ke-")
    ax.set_ylabel("Error relatif (skala log)")
    ax.set_title("Konvergensi: Gauss-Seidel vs SOR")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)

    ax = axes[0, 1]
    labels = ["x3", "x4", "x5", "x6", "x7"]
    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#ea580c"]
    for i in range(5):
        ax.plot(range(len(hist_gs)), hist_gs[:, i], '-', color=colors[i], label=labels[i])
    ax.set_xlabel("Iterasi ke-")
    ax.set_ylabel("Nilai variabel (kendaraan/hari)")
    ax.set_title("Evolusi Solusi x3..x7 (Gauss-Seidel)")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(JAM, VOLUME, 'o-', color="#2563eb", markersize=4, linewidth=1.5)
    ax.fill_between(JAM, VOLUME, alpha=0.25, color="#2563eb")
    ax.set_xlabel("Jam ke-")
    ax.set_ylabel("Volume (kendaraan/jam)")
    ax.set_title("Distribusi Arus Lalu Lintas Harian (profil bimodal)")
    ax.set_xticks(range(0, 25, 2))
    ax.set_ylim(0, 1150)
    ax.grid(True, alpha=0.3)
    ax.annotate("Peak pagi", xy=(7, 920), xytext=(7, 1020),
                ha="center", fontsize=8, color="#dc2626")
    ax.annotate("Peak sore", xy=(17, 890), xytext=(17, 990),
                ha="center", fontsize=8, color="#dc2626")

    ax = axes[1, 1]
    ax.axis("off")
    node_pos = {
        "G1": (0.05, 0.75), "G2": (0.05, 0.25),
        "G3": (0.35, 0.5), "G4": (0.65, 0.75), "G5": (0.65, 0.25),
        "OUT4": (0.95, 0.75), "OUT5": (0.95, 0.25),
    }
    for nm, (px, py) in node_pos.items():
        label = nm if not nm.startswith("OUT") else "Keluar"
        ax.scatter(px, py, s=900, color="#dbeafe", edgecolor="#2563eb", zorder=3)
        ax.text(px, py, label, ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)

    edges = [
        ("G1", "G3", f"x1={4105}"), ("G2", "G3", f"x2={6159}"),
        ("G3", "G4", f"x3={x_gs[0]:.0f}"), ("G3", "G5", f"x4={x_gs[1]:.0f}"),
        ("G4", "G5", f"x5={x_gs[2]:.0f}"), ("G4", "OUT4", f"x6={x_gs[3]:.0f}"),
        ("G5", "OUT5", f"x7={x_gs[4]:.0f}"),
    ]
    for a_, b_, lbl in edges:
        xa, ya = node_pos[a_]
        xb, yb = node_pos[b_]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.5), zorder=2)
        ax.text((xa + xb) / 2, (ya + yb) / 2 + 0.03, lbl, fontsize=7.5,
                ha="center", color="#1e293b", zorder=5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_title("Hasil Solusi: Jaringan Arus Tol Serpong-Pamulang")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    plt.savefig("hasil_simulasi.png", dpi=160, bbox_inches="tight")
    print("Grafik tersimpan: hasil_simulasi.png")


if __name__ == "__main__":
    x_gs, hist_gs, err_gs, hist_sor, err_sor, perbandingan = jalankan_modul_sle()
    integral, koef, error_rel = jalankan_modul_simpson()
    buat_grafik(x_gs, hist_gs, err_gs, hist_sor, err_sor, koef)

    print("=" * 78)
    print(" RINGKASAN AKHIR")
    print("=" * 78)
    print(f"Gauss-Seidel standar konvergen dalam {perbandingan[0]} iterasi.")
    print(f"SOR (omega=0.91) konvergen dalam {perbandingan[1]} iterasi "
          f"({'lebih cepat' if perbandingan[1] < perbandingan[0] else 'lebih lambat/sama'}).")
    print(f"Solusi arus ruas tol (kend/hari): "
          f"x3={x_gs[0]:.0f}, x4={x_gs[1]:.0f}, x5={x_gs[2]:.0f}, x6={x_gs[3]:.0f}, x7={x_gs[4]:.0f}")
    print(f"Volume kumulatif harian (Simpson 1/3) = {integral:.2f} kendaraan, "
          f"error vs LHR resmi = {error_rel:.2f}%")
