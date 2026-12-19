# BiLearn 本地版操作步驟（Windows／PowerShell）

目標：在 `D:\Projects\Bilearn` 跑 `BiLearn_local.ipynb`，證明 **yt-dlp 在本地可以下載 YouTube**（Colab 被要求登入），並用 RTX 5070 跑 Whisper；介面開在 `http://127.0.0.1:7860`。Colab 版保留不動。

## 0. 為什麼用 PowerShell 而不是 Ubuntu（WSL）

| 考量 | PowerShell（建議） | Ubuntu／WSL2 |
| --- | --- | --- |
| 專案在 `D:\` | 直接使用 | 變成 `/mnt/d/...`，跨系統讀寫較慢 |
| RTX 5070 | 裝好 Windows 驅動即可 | 也可以（用 Windows 驅動），多一層設定 |
| YouTube cookies | 可讀本機 Firefox 的登入狀態 | 讀不到 Windows 瀏覽器，要另外匯出 cookies.txt |
| 開啟 HTML 講義 | 檔案總管直接開 | 需要經過 `\\wsl$` |

要用 Ubuntu 的話，差異見文末附錄。

## 1. 一次性安裝工具

以下指令在 PowerShell 執行；裝完**關掉並重開**終端機與 VS Code（新的 PATH 才會生效）。

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.12 -e
winget install --id Gyan.FFmpeg -e
winget install --id DenoLand.Deno -e          # yt-dlp 解 YouTube 驗證需要的 JavaScript 執行環境
winget install --id Microsoft.VisualStudioCode -e   # 已安裝可略過；再裝 Python 與 Jupyter 擴充功能
# 選用：本地 LLM
winget install --id Ollama.Ollama -e
```

確認（重開終端機後）：

```powershell
nvidia-smi              # 右上角 CUDA Version 要 ≥ 12.8；太舊請到 NVIDIA 官網更新驅動
git --version
py -3.12 --version
ffmpeg -version
deno --version
```

## 2. 建立專案資料夾與 git

```powershell
New-Item -ItemType Directory -Force D:\Projects\Bilearn | Out-Null
Set-Location D:\Projects\Bilearn
git init -b main
git config user.name  "黃旭寬"        # 已設定過可略過
git config user.email "你的信箱"
```

把收到的檔案放進 `D:\Projects\Bilearn`，並把兩個檔案改名（下載時檔名開頭的點容易被去掉，所以先用沒有點的名字傳給你）：

```powershell
Rename-Item env.example .env.example
Rename-Item gitignore.txt .gitignore
```

此時資料夾應有：`BiLearn_local.ipynb`、`requirements.txt`、`.env.example`、`.gitignore`、`BiLearn 本地版操作步驟.md`。

## 3. 虛擬環境與套件

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned   # 只需一次；讓 Activate.ps1 可以執行
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1                          # 提示字元前面出現 (.venv) 才算成功
python -m pip install -U pip
```

先裝支援 RTX 50 系列（sm_120）的 torch，再裝其他套件：

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_arch_list())"
```

輸出要有 `True` 且清單中有 `sm_120`。沒有的話：

```powershell
pip uninstall -y torch
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
```

其他套件、鎖定版本、註冊 Jupyter kernel：

```powershell
pip install -r requirements.txt
pip freeze > requirements.lock.txt                    # 記錄實際版本，報告與重現用
python -m ipykernel install --user --name bilearn --display-name "BiLearn (.venv)"
```

## 4. 金鑰

```powershell
Copy-Item .env.example .env
notepad .env          # 填 GEMINI_API_KEY=...（ANTHROPIC_API_KEY 選填）
```

`.env` 列在 `.gitignore`，不會被 commit；也可以不寫 `.env`，改在介面上方貼上。

## 5. 把 Drive 上的資料搬到 `data\`

本地版的 `data\` 結構與 Drive 的 `Bilearn` 相同（`inputs`、`transcripts`、`prompts`、`lessons`、`library`、`logs`）。兩種做法擇一：

- **A（建議）**：在 Drive 網頁對 `folder/Bilearn` 按右鍵 →「下載」，把 zip 解壓縮，將 `Bilearn` **裡面的內容**放到 `D:\Projects\Bilearn\data\`。
- **B**：Notebook 設定格把 `SEED_FROM_DRIVE = True`，第一次執行時用 gdown 自動下載（檔案很多時可能失敗，失敗就改用 A）。

完成後應有 `data\transcripts\lee_sa1.json`、`data\inputs\profile.txt`、`data\inputs\pdf\attention.pdf`、`data\prompts\*.txt`。

## 6. 先在終端機測試 yt-dlp（報告證據）

```powershell
python -m yt_dlp --version
python -m yt_dlp -f "ba[ext=m4a]/ba" -o "data/inputs/media/yt_%(id)s.%(ext)s" "https://www.youtube.com/watch?v=4ORgpdfnX5o"
```

- 成功：截圖終端機（版本、`[jsc:deno]` 等訊息、下載完成），和 Colab 的 `Sign in to confirm you're not a bot` 錯誤放在同一頁對照。
- 本地也被要求登入：先用 **Firefox** 登入 YouTube，再加上 `--cookies-from-browser firefox`；Notebook 中則把 `YTDLP_COOKIES_BROWSER = "firefox"`。Windows 上的 Chrome／Edge 在開啟時會鎖住 cookie 檔，新版又有額外加密，常常讀不到。
- 測完可以刪掉這個檔案，讓 Notebook 的示範格重新下載一次。

## 7. 執行 Notebook

```powershell
code .
```

1. 開啟 `BiLearn_local.ipynb`，右上角「選取核心」選 **BiLearn (.venv)**（或 `.venv\Scripts\python.exe`）。
2. 按「全部執行」。第一次執行 Whisper 會下載約 1.6 GB 的模型。
3. 依序確認：
   - 環境檢查格：全部 V，GPU 顯示 RTX 5070 與 `sm_120`
   - 環境診斷格：「結論：V 全部通過」
   - **本地 YouTube 下載示範格**：印出標題、檔案大小、秒數（截圖）
   - 介面格：瀏覽器自動開啟 `http://127.0.0.1:7860`
4. 在介面 ① 貼上 YouTube 連結、轉寫方式選 Whisper，按開始；另開一個終端機執行 `nvidia-smi -l 2`，截圖 GPU 使用量。
5. 記下 28 分鐘講座在 RTX 5070 上的轉寫秒數，填進 Notebook 第 10 節與報告（Colab T4 約 650 秒）。

想把示範影片也轉寫，把示範格的 `TRANSCRIBE_DEMO = True`。

## 8. 選用：本地 LLM（Ollama）

```powershell
ollama pull qwen3:8b       # 約 5 GB；VRAM 不夠時改 qwen3:4b
```

設定格改 `PROVIDER = "ollama"`，重新「全部執行」。注意：

- 8 GB VRAM 下 `OLLAMA_NUM_CTX = 16384`，28 分鐘講座的大綱階段可能超過上限而被截斷（會出現「？ 已達 num_ctx 上限」）；建議用 3–5 分鐘短片比較。
- 本地模型失敗時不會自動改用雲端，這樣比較結果不會混在一起。
- 比較結果（同一短片：Gemini vs 本地模型的章節、字數、JSON 是否合格、耗時）可放進報告的「實作分支」。

## 9. commit 到 git

```powershell
git status                                        # 確認沒有 .env、.venv、影音檔
Select-String -Path *.ipynb -Pattern "AIza|sk-ant"  # 應該沒有任何輸出
git add .
git commit -m "BiLearn 本地版：本地 YouTube 下載、RTX 5070 Whisper、Ollama 選項"
```

要放到 GitHub：在網頁建立 **private** repo，再執行

```powershell
git remote add origin https://github.com/<帳號>/bilearn.git
git push -u origin main
```

## 10. 之後每次開始

```powershell
Set-Location D:\Projects\Bilearn
.\.venv\Scripts\Activate.ps1
code .        # 開 Notebook →「全部執行」
```

## 11. 常見問題

| 狀況 | 處理 |
| --- | --- |
| `Activate.ps1 無法載入` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `sm_120 is not compatible with the current PyTorch installation` | 依第 3 步重裝 cu128 版 torch |
| 終端機找得到 ffmpeg／deno，Notebook 找不到 | 完全關閉 VS Code 再開（PATH 在啟動時讀取） |
| `No supported JavaScript runtime could be found` | 安裝 Deno 後重開 VS Code；或 `python -m pip install -U "yt-dlp[default]"` |
| `Sign in to confirm you're not a bot` | 用 Firefox 登入 YouTube，設定 `YTDLP_COOKIES_BROWSER = "firefox"` |
| `Could not copy Chrome cookie database` | 關閉 Chrome 或改用 Firefox |
| 連接埠 7860 被占用 | 重跑介面格（會先關掉舊介面）；仍不行就重新啟動 kernel |
| `CUDA out of memory`（Ollama） | 改 `qwen3:4b`、把 `OLLAMA_NUM_CTX` 降到 8192，或改回 `PROVIDER = "gemini"` |
| Notebook 用到系統的 Python | 右上角核心改選 BiLearn (.venv)，重新執行環境檢查格 |

## 附錄：用 Ubuntu（WSL2）的差異

- 專案路徑 `/mnt/d/Projects/Bilearn`；venv 建在 Linux 端較快：`python3 -m venv ~/.venvs/bilearn && source ~/.venvs/bilearn/bin/activate`
- 工具：`sudo apt update && sudo apt install -y python3-venv ffmpeg git`；Deno：`curl -fsSL https://deno.land/install.sh | sh`
- GPU：只裝 Windows 端的 NVIDIA 驅動，WSL 內**不要**另裝 Linux 驅動；torch 安裝指令與第 3 步相同
- 用 VS Code 的 WSL 擴充功能開啟資料夾；`http://127.0.0.1:7860` 可從 Windows 瀏覽器開啟
- YouTube cookies：WSL 讀不到 Windows 瀏覽器，需用瀏覽器擴充功能匯出 `cookies.txt`，再自行在 yt-dlp 指令加 `--cookies cookies.txt`
- 「開啟 HTML」格的自動開啟只在 Windows 有效，WSL 下請手動開啟印出的路徑

## AI 使用聲明提醒

以下內容由 Claude（claude.ai）協助撰寫，請寫進 Notebook 首格的 AI 使用聲明與簡報第 16 頁，並附上對應的提問與回答截圖：

- `BiLearn_local.ipynb` 的所有程式格（由 Colab 版改寫：本地資料夾、`.env` 金鑰、Ollama、yt-dlp 本地化、介面改為本機網址）
- `requirements.txt`、`.env.example`、`.gitignore`
- 本操作步驟文件

Markdown 說明格只放了要點，請用自己的話撰寫；你自己執行、截圖、量測的數字與比較結論也請標明是你做的。
