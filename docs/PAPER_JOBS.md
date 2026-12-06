# Chạy lại toàn bộ số liệu cho paper ICME 2027 (hạn nộp 30/12/2026)

## 0. Các file của việc này

```
scripts/queue.sh            chạy một danh sách lệnh trong MỘT job, 1 GPU, tự nộp lại khi hết giờ
configs/queue_A.txt         lane A: đánh giá S/2 (Bảng I, IV, V, VIII, IX, Hình 5) + Bảng III (+ VII)
configs/queue_B.txt         lane B: toàn bộ B/2 (train lại SqueezeSiT-B/2, Bảng II, IX, Hình 4)
configs/queue_C.txt         lane C: 13 ablation của Bảng IV
tools/smoke_variants.py     kiểm tra nhanh mọi biến thể trên CPU (chạy đầu mỗi lane)
tools/sample_pairs.py       Hình 4: cùng noise và nhãn, CFG 1.5
tools/collect_results.py    in toàn bộ FID, bench, giờ GPU để điền bảng
```

Thay đổi trong các file có sẵn: xem mục "Paper experiments" trong `docs/CHANGES.md`.

## 1. Dựng lại server (một lần)

```bash
# trên Mac, trong Desktop/sit
git add -A ":!Claude outputs" && git commit -m "paper: ablation switches, queue jobs" && git push

# trên server
cd /media/ltnghia33 && git clone https://github.com/DanielNguyen-05/sit.git && cd sit
# nếu miniconda cũng mất: cài lại vào /media/ltnghia33/miniconda3 (đường dẫn trong scripts/env.sh), rồi
conda create -n sit python=3.12 -y && conda activate sit
pip install "torch==2.5.1+cu118" "torchvision==0.20.1+cu118" --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# từ Mac đẩy dữ liệu và checkpoint lên (khoảng 55GB; thay <user>@<server>)
rsync -avP data fid_ref <user>@<server>:/media/ltnghia33/sit/
rsync -avP --relative results/./baseline results/./method results/./baseline_B2 \
      <user>@<server>:/media/ltnghia33/sit/results/
```

`pretrained_models/` và `nested_*` không cần cho paper này.

## 2. Nộp job

Mỗi lane là MỘT job, 1 GPU, 8 CPU. Nộp tối đa 2 lane cùng lúc (quy tắc chống spam của cụm).

```bash
cd /media/ltnghia33/sit
mkdir -p logs/queue                       # bắt buộc trước lần nộp đầu tiên
python tools/smoke_variants.py --ckpt results/method/checkpoints/0400000.pt   # 1 phút, trên login node nếu được

sbatch --exclude=gpu04 --job-name=qA scripts/queue.sh configs/queue_A.txt
sbatch --exclude=gpu04 --job-name=qB scripts/queue.sh configs/queue_B.txt
# khi một trong hai lane xong:
sbatch --exclude=gpu04 --job-name=qC scripts/queue.sh configs/queue_C.txt
```

- Theo dõi: `cat logs/queue/qA_<jobid>.out` (mỗi dòng lệnh một dòng `ok` hoặc `FAILED`); log chi tiết
  của từng lệnh ở `logs/queue/queue_A/<số dòng>.log`.
- Hết 2 ngày, job tự nộp lại chính nó. Bị huỷ hay lỗi thì nộp lại đúng lệnh đó: dòng nào xong rồi
  sẽ được bỏ qua, training tiếp tục từ `latest.pt`.
- Lệnh `FAILED` không làm dừng hàng đợi. Sửa xong, nộp lại để chạy lại riêng dòng đó.

Ước tính trên A100: lane A ~55 giờ (≈ 15 giờ đánh giá + ~40 giờ Bảng III/VII), lane B ~45 giờ,
lane C ~70 giờ.

## 3. Lấy số

```bash
python tools/collect_results.py                 # tất cả
python tools/collect_results.py abl_            # chỉ ablation
```

Gửi lại output này (và `results/figures/loss_gap_S2.*`, `results/figures/samples_B2*.png`) để điền vào paper.

## 4. (Tuỳ chọn) sFID, IS, Precision, Recall cho Bảng IX

Các lần chạy seed 0 lưu 50K ảnh vào `results/<run>/fid/*_samples.npz`. Chấm bằng bộ chấm ADM
(TensorFlow, môi trường riêng; chưa được thử trên cụm này):

```bash
conda create -n adm python=3.10 -y && conda activate adm
pip install "tensorflow[and-cuda]==2.15.*" scipy requests tqdm
git clone https://github.com/openai/guided-diffusion /media/ltnghia33/guided-diffusion
wget -P fid_ref https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
srun --gres=gpu:1 --cpus-per-task=8 --mem=64G --exclude=gpu04 \
  python /media/ltnghia33/guided-diffusion/evaluations/evaluator.py \
  fid_ref/VIRTUAL_imagenet256_labeled.npz results/method/fid/0400000_SDE-Euler-250-cfg1.0-n50000_samples.npz
```

## Cờ mới cho train.py (mặc định = mô hình trong paper; checkpoint cũ load bình thường)

| Dòng Bảng IV / III | Cờ |
|---|---|
| w/o pooled branch | `--comp-branches query` |
| w/o query branch | `--comp-branches pool` |
| mask token + pos. emb. | `--decomp mask` |
| w/o skip fusion | `--no-skip-fusion` |
| w/o input-detail shortcut | `--no-detailer` |
| seq.-axis concat | `--comp-concat seq` |
| nearest unpooling | `--decomp nearest` |
| learned patch emb. in shortcut | `--shortcut patch` |
| adaLN-conditioned CAB | `--cab-adaln` |
| K = 16 / 64 | `--query-len 16` / `--query-len 64` |
| split 1-10-1 / 3-6-3 | `--split 1-10-1` / `--split 3-6-3` |
| HDiT-style merge | `--bottleneck merge` |
| shallow / narrow / param.-matched SiT | `MODEL=SiT-S/2-d7` / `SiT-S/2-w288` / `SiT-S/2-d14` với `train.sh baseline` |
