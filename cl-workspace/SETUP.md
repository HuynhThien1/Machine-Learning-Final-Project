# CO5175 – Group 14 · Setup môi trường (Task 1)

Kế hoạch: **3 dataset** (Seq-CIFAR-10, Seq-CIFAR-100, Seq-Tiny-ImageNet) × **4 method** (ER, DER/DER++, Co2L, CCLIS) × **buffer 200 và 500**.
Workspace này đã có sẵn code của cả 4 method (đã vá để chạy được), script tải dữ liệu, script smoke test và notebook cho Colab/Kaggle.

## 1. Cấu trúc thư mục

```
cl-workspace/
├── SETUP.md                       ← file này
├── code/
│   ├── CCLIS/     (github.com/lijy373/CCLIS)     → CCLIS
│   ├── Co2L/      (github.com/chaht01/Co2L)      → Co2L
│   └── mammoth/   (github.com/aimagelab/mammoth) → ER, DER, DER++
├── setup/
│   ├── requirements.txt           ← thư viện cần cài thêm (torch dùng bản có sẵn của Colab/Kaggle)
│   ├── apply_patches.py           ← các bản vá để code chạy được (xem mục 4); chạy lại không sao
│   ├── prepare_data.py            ← tải 3 dataset vào một thư mục dùng chung
│   └── smoke_test.sh              ← chạy 1 epoch × 2 task cho mọi method × dataset
└── notebooks/
    └── 00_setup_and_smoke_test.ipynb   ← mở trên Colab/Kaggle và chạy từ trên xuống
```

Code trong `code/` **đã được vá sẵn**. Repo gốc ở `D:\MasterHCMUT\CCLIS` vẫn giữ nguyên, chưa sửa gì.

## 2. Chạy ở đâu

Máy cá nhân không có GPU nên chỉ dùng để đọc và sửa code. Việc train làm trên **Colab hoặc Kaggle (GPU T4/P100)**, code lấy thẳng từ GitHub của nhóm:

| | Colab | Kaggle |
|---|---|---|
| Code | Notebook tự `git clone` repo (nhánh `master`) vào `/content/repo`; workspace là `/content/repo/cl-workspace` | Như Colab, vào `/kaggle/working/repo`. Cần bật *Settings → Internet* |
| Dataset | `/content/data`. Lần đầu tải rồi lưu `data_cache.tar` (~5,7 GB) lên Drive; các lần sau notebook tự giải nén từ Drive | `/kaggle/working/data` (dán link `data_cache.tar` vào `DATA_LINK`) |
| Kết quả / checkpoint | `MyDrive/CO5175-G14/runs` trên Drive, không mất khi hết phiên | `/kaggle/working/runs`, nhớ *Save Version* để giữ |

Các bước:
1. Push repo lên GitHub (xem README).
2. Mở notebook trên Colab qua link (thay tên tài khoản và repo):
   `https://colab.research.google.com/github/<tai-khoan>/<ten-repo>/blob/main/notebooks/00_setup_and_smoke_test.ipynb`
3. Chọn *Runtime → Change runtime type → T4 GPU*.
4. Sửa `REPO_URL` ở cell số 1, rồi *Runtime → Run all*.

Sửa code thì sửa trên máy cá nhân rồi push. Lần chạy sau, notebook sẽ tự `git pull` bản mới. Những gì sửa trực tiếp trong `/content` sẽ mất khi hết phiên.

## 3. Dataset: tải một lần, dùng chung cho cả 4 method

| Dataset | Thư mục | CCLIS/Co2L `--dataset` | Mammoth `--dataset` | Cách chia task |
|---|---|---|---|---|
| CIFAR-10 | `DATA/CIFAR10` | `cifar10` | `seq-cifar10` | 5 task × 2 lớp |
| CIFAR-100 | `DATA/CIFAR100` | `cifar100` | `seq-cifar100 --dataset_config 5tasks` | 5 task × 20 lớp |
| Tiny-ImageNet | `DATA/TINYIMG` | `tiny-imagenet` | `seq-tinyimg` | 10 task × 20 lớp |

- Với CCLIS/Co2L, truyền `--data_folder DATA/<thư mục>`. Với Mammoth, truyền `--base_path DATA/`. Như vậy Mammoth đọc đúng các file đã tải.
- Tiny-ImageNet ở đây là **bản đã xử lý sẵn dạng .npy** (20 shard, ảnh 64×64). Đây là định dạng mà cả CCLIS, Co2L và Mammoth đều đọc. Nó được tải bằng chính hàm của Mammoth (Hugging Face `aimagelab-ta/tinyimg`, nếu lỗi thì chuyển sang OneDrive). **Không dùng file zip gốc của Stanford**, vì code không đọc được định dạng đó.
- ⚠️ Mammoth mặc định chia CIFAR-100 thành **10 task × 10 lớp**, còn paper dùng 5 × 20. Vì vậy phải luôn thêm `--dataset_config 5tasks`.

## 4. Những gì đã vá (`setup/apply_patches.py`)

Chỉ sửa những chỗ làm code không chạy được. Phần thuật toán của các method giữ nguyên.

| # | Repo | Vấn đề | Cách sửa |
|---|---|---|---|
| 1 | CCLIS, Co2L | `tensorboard_logger` crash khi dùng protobuf ≥ 4 | Ép dùng protobuf bản pure-python |
| 2 | CCLIS, Co2L | `--syncBN` cần NVIDIA apex (Colab không có) | Bỏ qua kèm cảnh báo. syncBN chỉ có tác dụng khi chạy nhiều GPU |
| 3 | CCLIS, Co2L | torch ≥ 2.6 không load được checkpoint có lưu `opt` | Thêm `torch.load(..., weights_only=False)` |
| 4 | CCLIS, Co2L | `main_linear_buffer.py` gán cứng `data_folder='~/data/'` | Thêm tham số `--data_folder` |
| 5 | CCLIS | DataLoader của torch mới báo lỗi với `IS_Subset` | Thêm hàm `__getitems__` |
| 6 | Co2L | Không hỗ trợ CIFAR-100 | Thêm nhánh CIFAR-100, chép từ code CCLIS |
| 7 | Mammoth | Lúc khởi động import mọi dataset, có dataset cần open_clip và tải ~600 MB weight CLIP | Bỏ qua dataset nào import lỗi |
| 8 | CCLIS, Co2L, Mammoth | Nạp Tiny-ImageNet tốn ~14 GB RAM (3 bản float32), vượt RAM Colab (~12,7 GB) nên bị kill | Đọc từng shard và lưu dạng `uint8`, giá trị pixel giống hệt bản gốc, chỉ ~1,2 GB |
| 9 | Mammoth | Chạy tiếp từ checkpoint thì bị crash ở cuối khi tính forward transfer | Bỏ qua phần dữ liệu thiếu (nhóm không dùng forward transfer) |
| 10 | CCLIS (tuỳ chọn) | Loss tính task hiện tại bằng `target_labels[-1] // 2`, chỉ đúng khi mỗi task có 2 lớp | Cờ mới `--fix_task_mask` dùng `cls_per_task`. **Mặc định giữ đúng như code gốc** |

Patch số 10 nên được bàn trong nhóm. Với CIFAR-100 và Tiny-ImageNet, code gốc coi mọi lớp là "lớp cũ" khi áp trọng số IS. Có thể chạy cả hai phiên bản và đưa vào phần ablation/discussion.

## 5. Kết quả smoke test

`smoke_test.sh` đã chạy **21/21 PASS** gồm: CCLIS train + linear, Co2L train + linear, ER, DER, DER++, trên cả 3 dataset. Lần chạy này dùng **CPU với dữ liệu giả lập** (sandbox không có mạng và GPU). Lần đầu chạy notebook trên Colab là lúc kiểm tra thật với GPU và dữ liệu thật. Hãy ghi lại thời gian 1 epoch (cell cuối notebook) để ước lượng số phiên GPU cần cho full run.

## 6. Lệnh full run

Luôn `cd` vào một thư mục trong `RUNS` trước khi chạy CCLIS hoặc Co2L, vì hai repo này ghi output vào thư mục hiện tại.

### CCLIS (theo README / paper)
```bash
mkdir -p $RUNS/cclis && cd $RUNS/cclis
python $CODE/CCLIS/CCLIS/main.py --dataset cifar10 --data_folder $DATA/CIFAR10 \
  --batch_size 512 --model resnet18 --mem_size 200 --epochs 100 --start_epoch 500 \
  --learning_rate 1.0 --temp 0.5 --current_temp 0.2 --past_temp 0.1 \
  --distill_type PRD --distill_power 0.6 --cosine --seed 0
# linear eval (target_task = task cuối: 4 cho CIFAR, 9 cho Tiny)
python $CODE/CCLIS/CCLIS/main_linear_buffer.py --dataset cifar10 --data_folder $DATA/CIFAR10 \
  --learning_rate 0.05 --target_task 4 \
  --ckpt  save_weight_200_/cifar10_models/<tên_run>/ \
  --logpt save_weight_200_/logs/<tên_run>/
```
- Thư mục output là `save_weight_200_/` (có dấu `_` ở cuối). Trong README lại ghi `save_weight_200/`, đó là chỗ sai của README.
- CIFAR-100: đổi thành `--dataset cifar100 --data_folder $DATA/CIFAR100`.
- Tiny-ImageNet: đổi thành `--dataset tiny-imagenet --data_folder $DATA/TINYIMG --epochs 50`, và dùng `--target_task 9` khi linear eval.
- Hyperparameter riêng (lr, nhiệt độ) cho CIFAR-100 và Tiny-ImageNet **không có trong README**. Cần đối chiếu với Appendix của paper. Nếu paper không ghi thì dùng giống CIFAR-10 và ghi rõ trong báo cáo.
- Bị ngắt phiên giữa chừng: chạy lại đúng lệnh cũ, thêm `--resume_target_task <task đã xong>`.

### Co2L (theo README)
```bash
mkdir -p $RUNS/co2l && cd $RUNS/co2l
python $CODE/Co2L/main.py --dataset cifar10 --data_folder $DATA/CIFAR10 \
  --batch_size 512 --model resnet18 --mem_size 200 --epochs 100 --start_epoch 500 \
  --learning_rate 0.5 --temp 0.5 --current_temp 0.2 --past_temp 0.01 --cosine --seed 0
python $CODE/Co2L/main_linear_buffer.py --dataset cifar10 --data_folder $DATA/CIFAR10 \
  --learning_rate 1 --target_task 4 \
  --ckpt save_random_200/cifar10_models/<tên_run>/ --logpt save_random_200/logs/<tên_run>/
```

### ER, DER, DER++ (Mammoth)
```bash
cd $CODE/mammoth
python main.py --model derpp --dataset seq-cifar10 --buffer_size 200 \
  --lr 0.03 --alpha 0.1 --beta 0.5 --batch_size 32 --minibatch_size 32 --n_epochs 50 \
  --base_path $DATA/ --results_path $RUNS/mammoth/ --savecheck task \
  --enable_other_metrics 1 --seed 0
```
Hyperparameter tốt nhất, lấy từ `utils/best_args.py` của Mammoth (bản gốc dùng cho bài DER):

| Dataset | Buffer | ER | DER | DER++ | Epoch |
|---|---|---|---|---|---|
| seq-cifar10 | 200 | lr 0.1 | lr 0.03, α 0.3 | lr 0.03, α 0.1, β 0.5 | 50 |
| seq-cifar10 | 500 | lr 0.1 | lr 0.03, α 0.3 | lr 0.03, α 0.2, β 0.5 | 50 |
| seq-tinyimg | 200 | lr 0.1 | lr 0.03, α 0.1 | lr 0.03, α 0.1, β 1.0 | 100 |
| seq-tinyimg | 500 | lr 0.03 | lr 0.03, α 0.1 | lr 0.03, α 0.2, β 0.5 | 100 |
| seq-cifar100 | 500 | lr 0.1 | lr 0.03, α 0.3 | lr 0.03, α 0.1, β 0.5 | 50 |

- seq-cifar100 chỉ có giá trị cho buffer 500. Với buffer 200, tạm dùng chung giá trị đó và ghi chú lại.
- Mammoth mặc định chạy seq-tinyimg 50 epoch, còn bài DER dùng 100, nên cần truyền `--n_epochs 100`.
- Batch size 32 cho mọi cấu hình.

## 7. Lưu ý khi so sánh kết quả

- **Khác protocol đánh giá:** CCLIS và Co2L đánh giá bằng *linear eval* trên encoder đã đóng băng. ER và DER đánh giá *trực tiếp* bằng classifier train end-to-end. Cần ghi rõ điểm này trong báo cáo.
- **Average Forgetting:** Mammoth tự in ra khi có `--enable_other_metrics 1`. CCLIS và Co2L không tính sẵn. Phải chạy linear eval cho **mọi** `target_task = 0…T−1`, sau đó tính forgetting từ các file `acc_buffer_{t}.txt`.
- **Link trong proposal:** dòng của ER đang trỏ tới repo Co2L. Code ER thực ra nằm trong Mammoth, cùng chỗ với DER/DER++.

## 8. Full run chia việc song song (`notebooks/01_full_run.ipynb`)

Mỗi thành viên mở notebook này trên tài khoản Colab/Kaggle **của mình**, chọn **một job** ở cell 1 (`METHOD`, `DATASET`, `MEM`, `SEED`) rồi *Run all*.

- **Kết quả chung một chỗ:** chủ thư mục để cả hai thư mục trong `My Drive/2nd semester/ML/notebooks/`: `CO5175-G14` (kết quả, chứa `runs/`) và `CO5175-G14-data` (cache dữ liệu), rồi chia sẻ **thư mục cha `notebooks`** (hoặc từng thư mục) cho nhóm với quyền *Editor*. Mỗi thành viên vào *Shared with me*, thêm shortcut của thư mục được chia sẻ vào **gốc My Drive**. Notebook tự tìm `CO5175-G14` và `CO5175-G14-data`, kể cả khi chúng nằm trong shortcut của thư mục cha (`RUNS_ROOTS`, `CACHE_CANDIDATES`). Mỗi người vẫn chạy **bản copy notebook của riêng mình**, không chạy chung file notebook nằm trong thư mục chia sẻ.
- **Bị ngắt thì chạy lại y hệt:** `setup/run_full.sh` dò file trên Drive và chạy tiếp sau task cuối đã xong. Với CCLIS/Co2L, script dùng `--resume_target_task` và bỏ qua những lần linear eval đã có `acc_buffer_t.txt`. Với Mammoth, script dùng checkpoint mỗi task (kèm buffer), `--loadcheck` và `--start_from`. Nếu đổi cấu hình trong cùng một thư mục run, script sẽ từ chối.
- **Mặc định theo paper:** CCLIS/Co2L dùng 500 epoch cho task đầu, 100 epoch cho mỗi task sau (Tiny-ImageNet là 50), linear eval 100 epoch, chạy linear eval sau mọi task để tính Forgetting. ER/DER/DER++ dùng hyperparameter ở mục 6. Muốn chạy nhanh hơn thì đặt `START_EPOCH`, `EPOCHS`, `LIN_EPOCHS`, `MM_EPOCHS` ở cell 1 và ghi rõ trong báo cáo.
- **Co2L trên Tiny-ImageNet** bị hết bộ nhớ GPU T4 với batch 512 (do dùng 2 view mỗi ảnh). Dùng `BSZ = 256` và ghi chú lại, hoặc chạy trên GPU lớn hơn.
- **Bảng so sánh:** cell 5 chạy `setup/collect_results.py --runs RUNS`, xuất `RUNS/results_table.md` và `.csv`, gồm Class-IL, Task-IL, Forgetting (Class-IL), trạng thái từng run và số của paper (hiện mới có số CCLIS; số baseline lấy từ Table 1 của paper thì tự điền vào biến `PAPER` trong script).
