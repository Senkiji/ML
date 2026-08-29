import numpy as np

# ล็อก Seed เดียวกับสคริปต์หลัก

rng = np.random.default_rng(42)
N = 30
SIGMA = 0.2
TARGET_FN = lambda x: np.sin(np.pi * x)

# ดึงข้อมูลสุ่มจริงใน Trial ที่ 1 (ชุดเดียวกับที่รัน Monte Carlo)

x = rng.uniform(-1.0, 1.0, N)
y = TARGET_FN(x) + rng.normal(0.0, SIGMA, N)

# คำนวณค่าผลรวม (Sums) สำหรับพิสูจน์ด้วยมือ

print("=== ตัวเลขผลรวมจาก Trial ที่ 1 (สำหรับแทนในสูตรพิสูจน์มือ) ===")
print(f"n           = {N}")
print(f"sum(x)      = {np.sum(x):.5f}")
print(f"sum(y)      = {np.sum(y):.5f}")
print(f"sum(x^2)    = {np.sum(x**2):.5f}")
print(f"sum(y^2)    = {np.sum(y**2):.5f}")
print(f"sum(x * y)  = {np.sum(x * y):.5f}")
print(f"x_bar       = {np.mean(x):.5f}")
print(f"y_bar       = {np.mean(y):.5f}")

import numpy as np

# --- โค้ดส่วนสร้างข้อมูล Trial ที่ 1 ของคุณ ---

# (ใช้ rng ตัวเดียวกับที่คุณรันจนได้ sum(x) = 3.54832)


print("=" * 60)
print(f"{'i':<4} | {'x_i':<10} | {'y_i':<10} | {'x_i^2':<10} | {'x_i * y_i':<10}")
print("=" * 60)

for i in range(len(x)):
  x_val = x[i]
  y_val = y[i]
  print(
      f"{i+1:<4d} | {x_val:<10.5f} | {y_val:<10.5f} | {x_val**2:<10.5f} |"
      f" {x_val*y_val:<10.5f}"
  )

print("-" * 60)
print(
    f"{'Sum':<4} | {np.sum(x):<10.5f} | {np.sum(y):<10.5f} |"
    f" {np.sum(x**2):<10.5f} | {np.sum(x*y):<10.5f}"
)
