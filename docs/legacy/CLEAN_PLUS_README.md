# colongraph_final — SC16_v6_clean_plus

Bản final đóng gói từ đúng source đã chạy pilot seed0,100 coarse+30000 fine. Mã huấn luyện, rendering, loss, topology và cấu hình giữ nguyên byte-for-byte; xem `docs/PACKAGE_PROVENANCE.json`. Tên baseline/checkpoint vẫn là SC16_v6_clean_plus để giữ tương thích.

## Vị trí và nội dung

- Source dùng chính: `/home/robot/thanhnc/colongraph/colongraph_final`.
- Miniconda đã cài: `/home/robot/thanhnc/colongraph/.env` (không phải virtualenv).
- Dataset gốc: `/home/robot/thanhnc/colongraph_experiments/datasets`.
- Checkpoint30k, point_cloud và render/metric của hai pilot được giữ ở `/home/robot/thanhnc/colongraph/experiments/sc16_v6_clean_plus/run_01`.
- Báo cáo pilot được chép vào `docs/reports/sc16_v6_clean_plus/`.
- Bản đóng gói tar.gz chứa source, CUDA extension source, config, kiểm thử, chứng cứ và tài liệu; không nhúng dataset, Miniconda hay checkpoint nặng.
- `docs/CHECKPOINTS.json` trỏ đến checkpoint đã giữ. Toàn bộ clean_unified được giữ để so sánh.

## Chạy một scene mới

Chọn thư mục output mới trên ổ data_00. Ví dụ DynamicColon:

```bash
cd /home/robot/thanhnc/colongraph/colongraph_final
CUDA_VISIBLE_DEVICES=0 bash run.sh   /home/robot/thanhnc/colongraph_experiments/datasets/DynamicColon/data_transverse   /media/robot/data_00/colongraph_experiments/full_scenes/transverse_seed0 --geometry
```

Ví dụ C3VD/coloncrafter:

```bash
CUDA_VISIBLE_DEVICES=1 bash run.sh   /home/robot/thanhnc/colongraph_experiments/datasets/coloncrafter/c1_sigmoid2_t4_v4   /media/robot/data_00/colongraph_experiments/full_scenes/sigmoid2_seed0
```

Mỗi lệnh dùng seed0,100 coarse+30000 fine rồi cold reload, metric toàn bộ TEST và render TRAIN/TEST. `--geometry` đọc GT PLY DynamicColon chỉ trong đánh giá. Không dùng cờ này cho scene không có GT PLY. Không thay output thành thư mục run cũ. Chạy tối đa một scene mỗi GPU; các scene tiếp theo xếp tuần tự trên GPU đó. Đây là hướng dẫn chuẩn bị, chưa khởi chạy full scene.

Để chạy nền: dùng `nohup env CUDA_VISIBLE_DEVICES=0 bash run.sh ... > /absolute/logfile.log 2>&1 &`. File metric cuối ở `evaluation/iteration_30000_clean_plus/summary.json`; tình trạng train ở `status.json`.

## Kiểm chứng và môi trường

```bash
source activate.sh
python -B scripts/verify_source.py
python -B -m unittest discover -s tests -v
```

32 kiểm thử có fixture tham chiếu trong `tests/fixtures/v5_refine`, không cần source nhánh cũ. `docs/environment/` lưu cấu hình môi trường hiện tại để đối chiếu. Để cài trên máy mới, tạo Conda từ `environment.yml`, kích hoạt và chạy `bash scripts/install.sh`; CUDA extension cần biên dịch theo máy. Pip freeze là bản ghi provenance có thể chứa đường dẫn máy cũ, không dùng như hướng dẫn cài portable.

## Protocol và kết quả

Geometry2000FPS, appearance2000FPS, G3@2k, J8@5k, U8=150@10k, SC16 cố định; một gamma_auto cho cả hai scene. Bốn nhóm điều chỉnh depth/flatness, boundary+EMA/M2, RGB/fold và node setup được ghi đầy đủ trong `docs/v6_clean_plus_audit.md`.

| Metric | transverse | sigmoid2 |
|---|---:|---:|
| TEST PSNR |34.318835|29.254180|
| Fold RGB PSNR |29.002844|30.781328|
| LPIPS_A |0.209412|0.353608|
| Depth MSE raw (metric GT) |0.021173|N/A|
| CH |0.069321|N/A|
| HD95 |0.585474|N/A|

PSNR/Fold tăng ở cả hai cảnh so với clean_unified. CH giảm, nhưng chưa đạt mục tiêu .068; HD95 tăng từ .569953 lên .585474 và chưa đạt mục tiêu .55. Đóng gói final không có nghĩa mọi target đã đạt. Depth C3VD là prior ước lượng, không phải GT metric.

Báo cáo/source/log cũ đã lưu nén trước khi dọn; xem hồ sơ cleanup tại thư mục archives bên cạnh source final. Checkpoint và render cũ được xóa để lấy dung lượng; archive báo cáo không thay thế checkpoint.
