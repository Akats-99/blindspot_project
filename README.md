# Cảnh báo va chạm điểm mù ô tô (YOLO + mô phỏng offloading biên) — 100% Python

## Kiến trúc (theo đề bài)
| Service | Việc | File |
|---|---|---|
| S1 | Phát hiện vật chuyển động trong phạm vi cảnh báo (chạy trên xe, nhẹ) | `blindspot/motion.py` |
| S2 | Nhận diện + bám vết bằng YOLO/ByteTrack, ước lượng khoảng cách, TTC | `detector.py`, `risk.py` |
| S3 | Radar đo rộng/cao (**mô phỏng**, thay bằng driver thật) | `sensor.py` |
| Hợp nhất + cảnh báo | Đối chiếu camera–radar, chống nhiễu, hạn chót 3 s | `fusion.py`, `alert.py` |
| Offloading | Gửi server gần nhất, bận thì chuyển server kế tiếp (SimPy) | `edge_sim.py` |

## Cài đặt và chạy
```bash
pip install -r requirements.txt
python make_demo_video.py                         # video giả lập để thử
streamlit run app.py                              # GIAO DIỆN WEB (khuyên dùng): xem video + cảnh báo + mô phỏng
python main_video.py --source outputs/demo.mp4    # ra outputs/result.mp4, timings.json, events.json
python main_video.py --source 0 --show            # webcam
python main_sim.py --timings outputs/timings.json # so sánh 3 chính sách chọn server
python main_sim.py --timings outputs/timings.json --cache-cap 1 --vehicles 40   # kịch bản quá tải + cache hạn chế
```
Fine-tune thêm lớp "xe ba gác": gán nhãn (Roboflow/CVAT/LabelImg) → `python train.py` → đặt `best.pt` vào `config.MODEL_PATH`.

## Giới hạn cần biết (trung thực)
- Khoảng cách/TTC ước lượng bằng mô hình lỗ kim từ chiều cao bbox và chiều cao thực điển hình → **chỉ là ước lượng**; cần hiệu chỉnh camera (`FOCAL_RATIO`) và vẽ lại vùng `BLIND_SPOT`, `WARNING_RANGE` theo vị trí lắp camera thật.
- Radar là mô phỏng. Video demo là ảnh ghép tổng hợp, chưa phải dữ liệu thực tế → chưa có số liệu độ chính xác (precision/recall) nào.
- Mô phỏng mạng/server dùng tham số giả định (băng thông, tốc độ cloudlet…); chính sách `ect` là heuristic tham lam, chưa phải DQN như repo gốc. Có thể thay trong `edge_sim.POLICIES`.
- Model COCO không có lớp "xe ba gác": cần tự huấn luyện.
- Ý tưởng offloading + service caching tham khảo repo MR-Golzari/distributed-dag-offloading-caching (không sao chép mã, repo chưa ghi license); hãy trích dẫn bài báo khi viết báo cáo.