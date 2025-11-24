import numpy as np
import sys

# --- FUNGSI FORMATTING & VISUALISASI ---
def format_angka(n):
    """Menampilkan angka bulat tanpa .0, desimal max 2 digit, dan menangani -0."""
    val = float(n)
    if np.isclose(val, 0): 
        return "0" # Menghindari -0
    if val.is_integer():
        return f"{int(val)}"
    return f"{val:.2f}"

def cetak_matriks(judul, M, highlight_row=None):
    """Mencetak matriks dengan border dan highlight baris tertentu"""
    M = np.array(M, dtype=float)
    rows, cols = M.shape
    print(f"\n   {judul}")
    
    # Hitung lebar kolom otomatis
    col_widths = []
    for j in range(cols):
        max_w = max([len(format_angka(M[i, j])) for i in range(rows)])
        col_widths.append(max_w + 3)

    print("   " + "-" * (sum(col_widths) + cols + 1))
    for i in range(rows):
        line = "   |"
        for j in range(cols):
            val = format_angka(M[i, j])
            line += val.center(col_widths[j]) + "|"
        
        # Penanda baris yang sedang diproses
        if highlight_row is not None and i == highlight_row:
            line += " <--- FOKUS"
        print(line)
    print("   " + "-" * (sum(col_widths) + cols + 1))

def tampilkan_perhitungan_baris(nama_operasi, row_asal, operand, row_pengurang=None, hasil=None):
    """
    Menampilkan detail aritmatika per baris.
    Contoh: [2, 4] - 2 * [1, 1] = [0, 2]
    """
    fmt_row_asal = "[" + ", ".join([format_angka(x) for x in row_asal]) + "]"
    fmt_hasil = "[" + ", ".join([format_angka(x) for x in hasil]) + "]"
    
    print(f"\n   [DETAIL HITUNGAN] {nama_operasi}")
    
    if row_pengurang is None:
        # Operasi Pembagian Pivot: Row / Pivot
        print(f"   Logika: {fmt_row_asal} ÷ {format_angka(operand)}")
        print(f"   Hasil : {fmt_hasil}")
    else:
        # Operasi Eliminasi: Row_Target - (Faktor * Row_Pivot)
        fmt_row_pivot = "[" + ", ".join([format_angka(x) for x in row_pengurang]) + "]"
        print(f"   Logika: Baris Lama - ({format_angka(operand)} x Baris Pivot)")
        print(f"           {fmt_row_asal}")
        print(f"         - ({format_angka(operand)} x {fmt_row_pivot})")
        print(f"           -----------------------------------")
        print(f"   Hasil : {fmt_hasil}")

def print_header(text):
    print(f"\n{'='*60}")
    print(f" {text.center(58)} ")
    print(f"{'='*60}")

# --- INPUT MANUAL ---
def input_manual_data():
    print_header("INPUT MANUAL")
    try:
        n = int(input("1. Jumlah Variabel (misal 2 atau 3): "))
        print(f"\n2. Isi Matriks Koefisien A ({n}x{n}):")
        print("   (Ketik angka dipisah spasi, cth: 3 2 1)")
        A = []
        for i in range(n):
            while True:
                try:
                    raw = input(f"   Baris {i+1}: ")
                    row = [float(x) for x in raw.split()]
                    if len(row) != n: print(f"   [!] Harap isi {n} angka!"); continue
                    A.append(row); break
                except: print("   [!] Input salah.")

        print(f"\n3. Isi Vektor Hasil B ({n} angka dipisah spasi):")
        while True:
            try:
                raw = input(f"   Nilai B: ")
                B = [float(x) for x in raw.split()]
                if len(B) != n: print(f"   [!] Harap isi {n} angka!"); continue
                break
            except: print("   [!] Input salah.")
            
        return A, B, [f"x{i+1}" for i in range(n)]
    except: return None, None, None

# --- METODE CRAMER ---
def solve_cramer(A, B, var_names):
    print_header("METODE CRAMER (DETERMINAN)")
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float)
    
    cetak_matriks("Matriks Awal", A)
    
    # Det A
    det_A = np.linalg.det(A)
    print(f"\n1. MENGHITUNG DETERMINAN UTAMA (|A|)")
    print(f"   |A| = {format_angka(det_A)}")
    
    if np.isclose(det_A, 0):
        print("\n   [!] STOP: Determinan 0, tidak bisa dibagi (Singular).")
        return

    results = {}
    print(f"\n2. MENGHITUNG DETERMINAN VARIABEL (|Ai|)")
    
    for i in range(len(B)):
        var = var_names[i]
        Ai = A.copy()
        Ai[:, i] = B # Ganti kolom
        
        det_Ai = np.linalg.det(Ai)
        
        print(f"\n   --- Mencari {var} ---")
        print(f"   Ganti Kolom ke-{i+1} dengan B:")
        cetak_matriks(f"Matriks A_{var}", Ai)
        
        print(f"   Hitung Determinan A_{var}:")
        print(f"   |A_{var}| = {format_angka(det_Ai)}")
        print(f"   Hitung Nilai {var}:")
        print(f"   {var} = |A_{var}| ÷ |A|")
        print(f"   {var} = {format_angka(det_Ai)} ÷ {format_angka(det_A)} = {format_angka(det_Ai/det_A)}")
        results[var] = det_Ai/det_A

    print_header("HASIL AKHIR")
    for k, v in results.items(): print(f"   {k} = {format_angka(v)}")

# --- METODE GAUSS-JORDAN ---
def solve_gauss_jordan(A, B):
    print_header("METODE GAUSS-JORDAN (OBE)")
    A = np.array(A, dtype=float)
    B = np.array(B, dtype=float).reshape(-1, 1)
    M = np.hstack([A, B]) # Augmented
    rows, cols = M.shape
    
    cetak_matriks("Matriks Augmented Awal [A|B]", M)
    
    for i in range(rows):
        print(f"\n{'-'*20} LANGKAH FOKUS KOLOM {i+1} {'-'*20}")
        
        # 1. PIVOTING (Bagi baris agar diagonal jadi 1)
        pivot = M[i, i]
        print(f"\n>> TARGET 1: Jadikan diagonal baris {i+1} (angka {format_angka(pivot)}) menjadi 1.")
        
        if np.isclose(pivot, 0):
            print("   [!] Pivot 0 terdeteksi (perlu tukar baris - fitur ini skip di demo simpel).")
            continue
            
        if not np.isclose(pivot, 1):
            row_lama = M[i].copy()
            M[i] = M[i] / pivot
            tampilkan_perhitungan_baris(f"Baris {i+1} dibagi {format_angka(pivot)}", row_lama, pivot, hasil=M[i])
            cetak_matriks(f"Update Baris {i+1}", M, highlight_row=i)
        else:
            print("   (Sudah bernilai 1, tidak perlu dibagi)")

        # 2. ELIMINASI (Nol-kan baris lain)
        print(f"\n>> TARGET 2: Nol-kan angka lain di kolom {i+1}.")
        for j in range(rows):
            if i != j:
                factor = M[j, i]
                if not np.isclose(factor, 0):
                    print(f"\n   -> Mengurus Baris {j+1} (angka {format_angka(factor)} harus jadi 0)")
                    row_target_lama = M[j].copy()
                    row_pivot = M[i].copy()
                    
                    # Rumus: Baris_J = Baris_J - (Faktor * Baris_I)
                    M[j] = M[j] - factor * M[i]
                    
                    tampilkan_perhitungan_baris(
                        f"Baris {j+1} dikurangi ({format_angka(factor)} x Baris {i+1})", 
                        row_target_lama, factor, row_pengurang=row_pivot, hasil=M[j]
                    )
                    cetak_matriks(f"Update Baris {j+1}", M, highlight_row=j)

    print_header("HASIL AKHIR")
    cetak_matriks("Bentuk Eselon Baris Tereduksi", M)
    print("\n   Solusi:")
    vars = ['x', 'y', 'z', 'w']
    for k in range(rows):
        nm = vars[k] if k < 4 else f"x{k+1}"
        print(f"   {nm} = {format_angka(M[k, -1])}")

# --- MAIN ---
if __name__ == "__main__":
    while True:
        print("\n" + "="*40)
        print("   KALKULATOR STEP-BY-STEP SPL   ")
        print("="*40)
        print("1. Latihan Hal 3 No 1 (Cramer 2 Variabel)")
        print("2. Latihan Hal 3 No 2 (Cramer 2 Variabel)")
        print("3. Latihan Hal 3 No 3 (Cramer 3 Variabel)")
        print("4. Latihan Hal 6 (Gauss-Jordan)")
        print("5. Input Manual (Bisa pilih metode)")
        print("0. Keluar")
        
        p = input("\nPilih (0-5): ")
        if p=='1': solve_cramer([[3,3],[1,1]], [5,2], ['x','y'])
        elif p=='2': solve_cramer([[-3,2],[8,-4]], [1,8], ['x1','x2'])
        elif p=='3': solve_cramer([[1,1,-1],[3,-4,2],[2,5,1]], [6,-2,0], ['x1','x2','x3'])
        elif p=='4': solve_gauss_jordan([[1,1,2],[2,4,-3],[3,6,-5]], [9,1,0])
        elif p=='5': 
            A, B, V = input_manual_data()
            if A:
                m = input("Metode (1:Cramer, 2:Gauss-Jordan): ")
                if m=='1': solve_cramer(A,B,V)
                elif m=='2': solve_gauss_jordan(A,B)
        elif p=='0': break