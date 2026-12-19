# Transformer 模型的架構與自注意力機制解析

> 來源：Attention Is All You Need（https://arxiv.org/pdf/1706.03762）

本文件旨在解決傳統序列轉換模型高度依賴循環或卷積神經網路、導致序列計算無法平行化及長距離依賴學習困難的問題。作者提出了全新的「Transformer」架構，完全捨棄循環與卷積，改由多頭自注意力機制（Multi-Head Attention）構築編碼器與解碼器。實驗顯示該模型在機器翻譯任務（如 WMT 2014 英德與英法翻譯）上大幅超越現有最佳成果與整合模型，且訓練成本顯著降低，同時也能良好地泛化至英語選言句法分析等其他任務。對具備圖神經網路與自然語言處理背景的學習者而言，其完全基於注意力機制的矩陣平行化運算設計與路徑複雜度分析，是理解現代大型語言模型底層核心的關鍵。

## 1. 序列轉換與注意力機制的背景動機（[p.1](https://arxiv.org/pdf/1706.03762#page=1)）

**本章要回答的問題**：為什麼傳統循環神經網路（Recurrent Neural Networks, RNN）在處理序列時無法平行化且難以學習長距離依賴？

**直覺**：這就像是一條長長的資訊傳遞鏈，每個人只能把訊息悄悄話告訴下一個人。如果你想知道第 100 個人聽到了什麼，訊息必須依序通過前面 99 個人，這不僅速度慢（無法平行化），而且傳到後面常常會失真（梯度消失或爆炸，難以學習長距離依賴）。在圖神經網路中，這類似於訊息傳遞受限於固定的鄰居迭代步數，而全注意力機制（Full Attention Mechanism）則試圖打破這種依賴鏈，讓任意節點（或詞彙）之間能直接建立一對一的捷徑（補充）。

**正式說明**：在序列模型中，循環模型通常沿著符號位置 $t$ 因子化計算，產生隱藏狀態 $h_t$，其函數關係為 $h_t = f(h_{t-1}, x_t)$，其中 $x_t$ 為時間步 $t$ 的輸入，這項特性導致計算具備強烈的序列相依性，無法在訓練時跨時間步平行化（p.2）。為了衡量隨機變數的波動，若假設查詢向量 $q$ 與鍵向量 $k$ 的分量是獨立隨機變數，且均值為 0、變異數為 1，則它們的點積 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的均值為 0 且變異數為 $d_k$（p.4）。當維度 $d_k$ 很大時，點積數值會過大，推入使 softmax 函數梯度極小的區域，這正是為什麼需要引入縮放因子 $\frac{1}{\sqrt{d_k}}$ 的統計學與隨機過程原因（p.4）。

**例子**：考慮一個長度為 3 的句子「The Law will never be perfect」（p.14）。在 RNN 架構中，計算第 5 個字「perfect」的隱藏狀態時，必須依序經過「The」、「Law」、「will」、「never」四個步驟。而在 Transformer 架構中，由於採用了基於注意力機制的編碼器（Encoder）堆疊 $N = 6$ 層結構，每一層包含多頭自注意力機制（Multi-Head Self-Attention）與位置式完全連接前饋網路（Position-wise Feed-Forward Network），透過殘差連接（Residual Connection）與層正規化（Layer Normalization），其輸出維度保持在 $d_{\text{model}} = 512$，讓任意兩個位置之間的計算路徑長度直接降為常數級別（p.3, p.6）。

**常見誤解**：初學者常以為 Transformer 完全不需要任何順序資訊就能辨識句意，但事實上因為其捨棄了循環與卷積結構，模型本身對順序毫無所悉，必須額外透過位置編碼（Positional Encoding）將絕對或相對位置注入輸入嵌入（Input Embeddings）中（p.6）。另一個誤解是認為注意力機制不需要計算矩陣乘法，但實際上它是透過高度最佳化的矩陣運算同時處理所有查詢矩陣 $Q$、鍵矩陣 $K$ 與值矩陣 $V$（p.4）。

**小結**：
1. 傳統 RNN 因時間遞迴特性無法在訓練階段平行化序列計算。
2. 點積注意力機制在高維度下會因變異數增大導致 softmax 梯度過小，故需進行縮放。
3. Transformer 捨棄循環與卷積，完全依賴注意力機制來捕捉全域依賴關係並大幅提升訓練效率。

> 📌 **先備補充**：本章運用了線性代數中的矩陣運算與高維向量內積性質，以及隨機過程裡隨機變數之均值與變異數的數學推導。當處理高維隨機向量的點積時，需掌握其變異數隨維度線性成長的特性，這對理解注意力機制的縮放設計至關重要。

## 2. 編碼器與解碼器堆疊架構（[p.3](https://arxiv.org/pdf/1706.03762#page=3)）

**本章要回答的問題**：如何透過堆疊多層次子網路來建構完整的編碼器與解碼器結構？

**直覺**：這就像是在建構一座異質圖神經網路（Graph Neural Network, GNN）的深層運算管線，每一層都會將節點特徵透過鄰居聚合進行更新（補充）。不過，GNN 的訊息傳遞通常是依賴圖的拓樸結構來傳遞，而這裡的編解碼器則是透過自我注意力機制與前饋網路進行全域特徵的非線性變換，因此不需要邊的索引來限制訊息流動（補充）。

**正式說明**：Transformer 的編碼器（Encoder）由 $N = 6$ 個相同的層堆疊而成，其中每一層包含兩個子層：一個是多頭自我注意力機制（Multi-Head Self-Attention），另一個是簡單的逐位置全連接前饋網路（Position-wise Feed-Forward Network）。在每個子層周圍，模型都採用了殘差連接（Residual Connection），隨後進行層正規化（Layer Normalization, LayerNorm） (p.3)。其數學表達式定義為：$$\text{LayerNorm}(x + \text{Sublayer}(x))$$ 其中 $x$ 表示子層的輸入向量，$\text{Sublayer}(x)$ 是由子層本身所實現的函數，為了讓殘差連接能夠順利相加，模型中所有的子層與嵌入層所產生的輸出維度皆固定為 $d_{\text{model}} = 512$ (p.3)。解碼器（Decoder）同樣由 $N = 6$ 個相同的層堆疊而成，但除了編碼器原有的兩個子層外，解碼器在兩者之間插入了第三個子層，用來對編碼器的輸出執行多頭注意力機制（即編碼器-解碼器注意力） (p.3)。此外，解碼器修改了自我注意力子層，透過遮罩（Masking）技術防止模型的位置去關注後續位置，結合輸出嵌入向右偏移一個位置的特性，確保位置 $i$ 的預測僅能依賴小於 $i$ 的已知輸出 (p.3)。

**例子**：假設輸入序列的特徵維度 $d_{\text{model}} = 512$，當某個詞彙的嵌入向量 $x$ 通過編碼器某一層的子層後，輸出 $\text{Sublayer}(x)$ 的維度保持 512 維不變。接著將 $x$ 與 $\text{Sublayer}(x)$ 進行元素相加（Element-wise Addition），得到一個 512 維的新向量，最後再送入層正規化函數中調整均值與變異數，產出穩定的 512 維特徵表示供下一層使用（補充）。

**常見誤解**：初學者常誤以為解碼器中的遮罩（Masking）是把整句話的所有未來資訊全部永久刪除，再也不參與訓練；但實際上它只是在訓練或推論時透過將注意力矩陣中對應未來非法連接的值設為 $-\infty$，讓它們在經過 softmax 函數後機率歸零，從而保護自體迴歸（Auto-regressive）性質，避免作弊（補充）。

**小結**：
1. 編碼器與解碼器皆由 $N = 6$ 個相同層堆疊而成，每個子層的輸出維度固定為 512。
2. 每個子層皆搭配殘差連接與層正規化以穩定深層網路訓練。
3. 解碼器額外包含編碼器-解碼器注意力子層，並透過遮罩機制確保自體迴歸性質。

## 3. 縮放點積與多頭注意力機制（[p.4](https://arxiv.org/pdf/1706.03762#page=4)）

**本章要回答的問題**：如何利用矩陣運算同時計算多個表示子空間的注意力權重？

**直覺**：這就像是在處理圖神經網路（Graph Neural Network, GNN）中的多頭注意力機制，我們把每個詞或節點看作圖上的節點，而查詢（Query, $Q$）與鍵（Key, $K$）的內積就像是計算節點之間的邊權重（也就是鄰接矩陣的元素），值（Value, $V$）則是節點的特徵矩陣。不過，這個比方在處理高維特徵時不成立，因為如果特徵維度 $d_k$ 太大，內積的值會隨之膨脹，導致機率分佈過於極端（即 Softmax 的梯度趨近於零），這在圖神經網路中也常需要透過縮放來解決（補充）。

**正式說明**：注意力函數將查詢、鍵、值和輸出視為向量。對於一組查詢、鍵與維度 $d_k$、值維度 $d_v$，我們將查詢與所有鍵計算點積，除以 $\sqrt{d_k}$ 後套用 Softmax 函數來獲得對值的權重（p.4）。為了同時處理一組查詢，我們將其打包成矩陣 $Q$、$K$、$V$，其矩陣輸出公式為：
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V \quad (1)$$
其中 $Q \in \mathbb{R}^{n \times d_k}$、$K \in \mathbb{R}^{m \times d_k}$、$V \in \mathbb{R}^{m \times d_v}$。為了防止當 $d_k$ 很大時點積過大而把 Softmax 函數推入梯度極小的區域，我們必須除以 $\sqrt{d_k}$（p.4）。假設 $q$ 和 $k$ 的分量是獨立隨機變數，具有均值 0 和變異數 1，則其點積的變異數為 $d_k$（p.4 註 4）。進一步地，多頭注意力機制（Multi-Head Attention）透過 $h$ 個不同的學習線性投影，將 $d_{\text{model}}$ 維度的 $Q, K, V$ 分別投影到 $d_k, d_k, d_v$ 維度，並平行執行注意力函數（p.4-5）：
$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O$$
其中 $\text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$，且投影參數矩陣為 $W_i^Q \in \mathbb{R}^{d_{\text{model}} \times d_k}, W_i^K \in \mathbb{R}^{d_{\text{model}} \times d_k}, W_i^V \in \mathbb{R}^{d_{\text{model}} \times d_v}, W^O \in \mathbb{R}^{hd_v \times d_{\text{model}}}$（p.5）。本文採用 $h = 8$ 個平行注意力層，且 $d_k = d_v = d_{\text{model}}/h = 64$（p.5）。

**例子**：假設我們有 $d_k = 4$，矩陣 $Q$ 與 $K$ 的某一項點積計算結果為 8。若不進行縮放，直接除以 $\sqrt{4} = 2$ 後得到 4。假設經過 Softmax 之前的原始值為 4，代入指數運算後數值差異會被放大；若維度 $d_k = 100$，未縮放的點積可能達到 10 或更高，導致 Softmax 飽和，而縮放因數 $\sqrt{100} = 10$ 能有效將數值壓回適當範圍，保持梯度流通（補充）。

**常見誤解**：初學者常誤以為多頭注意力機制會大幅增加計算量，但實際上由於每個頭的維度縮減為 $d_k = d_v = d_{\text{model}}/h$，其總計算成本與具有完整維度的單頭注意力大致相同（p.5）。另一個誤解是認為 $\sqrt{d_k}$ 只是隨便選的一個常數，但它其實是基於隨機過程中的變異數縮放推導而來的（p.4 註 4）。

**小結**：
1. 縮放點積注意力透過除以 $\sqrt{d_k}$ 避免高維度下 Softmax 梯度消失的問題。
2. 矩陣化運算 $QK^T$ 能夠同時對整批查詢與鍵進行平行計算。
3. 多頭注意力允許模型同時從多個不同的表示子空間中聯合萃取資訊（p.5）。

> 📌 **先備補充**：本章推導縮放點積的縮放因數時會用到隨機過程中的獨立隨機變數相加之變異數疊加性質，即若 $q$ 與 $k$ 的分量是均值為 0、變異數為 1 的獨立隨機變數，其點積的變異數會等於維度大小 $d_k$。同時，在處理矩陣乘法與線性投影時，需要具備線性代數中矩陣維度相容與子空間投影的基礎概念。

## 4. 位置編碼與前饋網路（[p.5](https://arxiv.org/pdf/1706.03762#page=5)）

**本章要回答的問題**：在沒有迴圈與卷積的情況下如何注入序列中的位置資訊？

**直覺**：想像你在處理圖神經網路（Graph Neural Networks, GNN）時，若要把節點的空間座標或鄰接特徵加進去，但如果不加，GNN 就只剩下一堆無序的袋裝節點（Bag of Nodes），無法區分誰和誰相鄰。同樣地，Transformer 透過自我注意力機制（Self-Attention）平行看完全部的詞彙，這賦予了它強大的全域視野，但也帶來了一個致命弱點：它對詞序完全「失明」——把一句話倒過來看，它算出來的注意力分佈和原本一模一樣。這個比方不完全成立的地方在於，GNN 的圖結構是透過明確的邊（Edges）與鄰接矩陣來定義拓樸，而 Transformer 的注意力則是全連線的，因此必須額外手動「注入」位置訊號，才能讓模型知道哪個詞在前面、哪個在後面（p.6）。

**正式說明**：由於 Transformer 模型既不包含迴圈（Recurrence）也沒有卷積（Convolution），為了讓模型能利用序列的順序，必須在編碼器（Encoder）與解碼器（Decoder）底部的輸入嵌入（Input Embeddings）加上「位置編碼（Positional Encoding）」（p.6）。這些位置編碼具有與嵌入相同的維度 $d_{\text{model}}$（模型維度），使得兩者可以相加（p.6）。作者使用不同頻率的正弦（Sine）與餘弦（Cosine）函式來定義：
$$\text{PE}_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
$$\text{PE}_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)$$
其中 $pos$（位置）是字詞在序列中的絕對位置，$i$（維度）是維度索引，波長形成從 $2\pi$ 到 $10000 \cdot 2\pi$ 的幾何級數（p.6）。此外，除了注意力子層外，每個層還包含一個位置前饋網路（Position-wise Feed-Forward Networks），對每個位置分別且相同地應用兩個線性轉換與一個 ReLU 啟動函式（p.5）：
$$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$
其中 $x$ 是輸入，$W_1, W_2$ 是權重矩陣，$b_1, b_2$ 是偏差向量，輸入與輸出維度為 $d_{\text{model}} = 512$，內層維度為 $d_{ff} = 2048$（p.5）。

**例子**：假設我們有一個長度為 $pos = 1$ 的字詞，其維度 $i = 0$，且模型維度 $d_{\text{model}} = 512$。根據公式，該位置的第一個偶數維度分量會是 $\sin(1 / 10000^0) = \sin(1) \approx 0.841$。這個數值會直接與該詞的詞嵌入（Word Embedding）對應維度相加，形成一個帶有位置特徵的混合向量，再送入後續的 Transformer 層中（p.6）。

**常見誤解**：初學者常以為位置編碼是用乘法直接乘在詞嵌入上，或者認為位置編碼是透過模型訓練自動學出來的引數。正確的理解是：原始論文中採用的是固定且基於三角函式的數學公式直接相加，這樣設計的好處在於波長的幾何級數特性允許模型更容易透過相對位置來學習，甚至可能外推到比訓練時更長的序列（p.6）。

**小結**：1. Transformer 因缺乏迴圈與卷積結構，必須藉由位置編碼來補足序列順序感知能力。2. 位置編碼利用不同頻率的正弦與餘弦函式產生，並直接與輸入嵌入相加。3. 位置前饋網路則透過全連線層對各個位置進行獨立的非線性特徵轉換。

## 5. 計算複雜度與自我注意力機制評比（[p.6](https://arxiv.org/pdf/1706.03762#page=6)）

**本章要回答的問題**：自我注意力機制在計算複雜度與最大路徑長度上為何優於傳統架構？

**直覺**：這就像是在資料結構中，傳統的循環神經網路（Recurrent Neural Network, RNN）如同一個單向的「鏈結串列（Linked List）」，你必須從頭到尾走訪每一個節點才能找到第 $n$ 個元素，這在演算法分析中需要 $O(n)$ 的時間；而自我注意力機制（Self-Attention）則像是「雜湊表（Hash Table）」或是陣列的隨機存取，能夠在常數時間 $O(1)$ 內直接建立任意兩個元素之間的關聯（p.6）。然而，這個比方不完全成立的地方在於，鏈結串列的空間與更新是循序且動態省記憶體的，但自我注意力在處理長序列時，其矩陣相乘的計算量與記憶體消耗會隨著序列長度呈平方級成長（p.6–7）。

**正式說明**：在序列長度為 $n$、表示維度為 $d$、卷積核心大小為 $k$、限制注意力鄰居大小為 $r$ 的條件下，我們可以從三個維度來評估各類層類型（Layer Type）：總計算複雜度（Complexity per Layer）、序列操作數（Sequential Operations）以及最大路徑長度（Maximum Path Length）（p.6）。自我注意力層的每層計算複雜度為 $O(n^2 \cdot d)$，其序列操作數為常數 $O(1)$，最大路徑長度亦為 $O(1)$（p.6）。相較之下，循環層的每層計算複雜度為 $O(n \cdot d^2)$，序列操作數為 $O(n)$，最大路徑長度為 $O(n)$（p.6）。當序列長度 $n$ 小於表示維度 $d$ 時（這在現代機器翻譯中很常見），自我注意力的計算速度會超越循環層（p.6–7）。

**例子**：假設我們有一個長度 $n = 4$ 的短句子與維度 $d = 2$ 的向量表示（補充）。對於自我注意力層而言，其計算複雜度與序列長度平方成正比，即 $4^2 \times 2 = 32$ 的運算規模，且需要 $O(1)$ 的序列操作步驟；而對於循環神經網路，其序列操作數隨著長度線性成長，需要完整的 4 個循序步驟才能完成整個序列的特徵傳遞。

**常見誤解**：初學者常誤以為「自我注意力機制的計算複雜度 $O(n^2 \cdot d)$ 永遠比循環網路的 $O(n \cdot d^2)$ 高」。正確的理解是：當序列長度 $n$小於特徵維度 $d$（例如短句子搭配較大的隱藏層維度）時，自我注意力的計算速度反而比循環層更快（p.6–7）。另一個誤解是認為卷積網路不需要任何堆疊即可捕捉全域依賴，但實際上單一卷積層無法連接所有位置，必須透過多層堆疊或膨脹卷積（Dilated Convolutions）來增加路徑長度（p.7）。

**小結**：
- 自我注意力機制透過常數級的序列操作與最大路徑長度 $O(1)$，大幅提升了長距離依賴的學習效率。
- 當序列長度小於表示維度時，自我注意力層的計算速度優於傳統循環神經網路。
- 為了在超長序列任務中保持高效，未來可透過限制鄰居大小 $r$ 的區域性自我注意力來將最大路徑長度控制在 $O(n/r)$（p.7）。

> 📌 **先備補充**：在演算法與資料結構中，時間複雜度分析（如大 O 符號 $O(\cdot)$）與矩陣乘法的計算成本是評估模型運算效率的基礎工具。

## 6. 模型訓練與正規化策略（[p.7](https://arxiv.org/pdf/1706.03762#page=7)）

**本章要回答的問題**：如何設定超參數、優化器及正規化方法以高效訓練 Transformer 模型？

**直覺**：這就像是在調校一個高通量的資料流傳輸系統，當我們透過平行運算讓資料灌進來時，如果沒有設置好學習率的動態調變與水管防漏（正規化），整個系統要嘛因為流量過大而震盪崩潰，要嘛在節點間過擬合（Overfitting）。不過，這比方不完全成立的地方在於，模型訓練不是單純的管線流量控制，而是要在高維度的損失曲面上進行動態優化（補充）。

**正式說明**：在訓練階段，資料集採用 WMT 2014 英文-德文（English-German）資料集（約 4.5 百萬句對）與英文-法文（English-French）資料集，並透過位元組對編碼（Byte-Pair Encoding, BPE）進行切詞 (p.7)。為了在硬體上發揮最高效率，模型使用 Adam 優化器 (Adam optimizer) 進行權重更新，其超參數設定為 $\beta_1 = 0.9$、$\beta_2 = 0.98$ 與 $\epsilon = 10^{-9}$ (p.7)。學習率（Learning rate）隨訓練步數動態調整的公式如下：
$$\text{lrate} = d_{\text{model}}^{-0.5} \cdot \min(\text{step\_num}^{-0.5}, \text{step\_num} \cdot \text{warmup\_steps}^{-1.5})$$
其中 $d_{\text{model}}$ 為模型的隱藏層維度，$\text{step\_num}$ 代表目前的訓練步數（Training steps），$\text{warmup\_steps}$ 設定為 4000 (p.7)。此公式在前 4000 步讓學習率線性增加，之後與步數的平方根成反比遞減。此外，模型採用三種正規化策略：殘差 Dropout（Residual Dropout）以 $P_{\drop} = 0.1$ 的比率作用於子層輸出與嵌入層總和，以及標籤平滑（Label Smoothing）設定 $\epsilon_{ls} = 0.1$ 來提升準確率 (p.8)。

**例子**：假設模型在第 2000 步時，根據上述公式處於線性成長階段，學習率會隨著 $\text{step\_num}$ 增加而逐步爬升；當跨過 4000 步的熱身期後，學習率則會轉為依循 $\text{step\_num}^{-0.5}$ 逐步遞減，確保後期權重更新趨於平穩細緻（補充）。

**常見誤解**：初學者常認為標籤平滑（Label Smoothing）會讓模型對預測結果更加確信、降低不確定性，但事實上，標籤平滑刻意讓模型變得稍微「有些不確定」，這反而能有效防止過擬合並提升整體的 BLEU 分數 (p.8)。另一個誤解是認為 Adam 優化器的學習率是固定不變的，但 Transformer 中採用的是具備預熱（Warmup）與遞減機制的動態學習率排程 (p.7)。

**小結**：
1. 訓練過程採用 Adam 優化器並配合動態學習率排程，在前 4000 步進行預熱後隨步數遞減 (p.7)。
2. 批次處理以大約 25000 個來源與目標 Token 的近似長度進行分組 (p.7)。
3. 透過殘差 Dropout 與標籤平滑來加強正規化，有效避免模型過擬合並提高準確度 (p.8)。

## 7. 機器翻譯實驗成果與模型變體評估（[p.8](https://arxiv.org/pdf/1706.03762#page=8)）

**本章要回答的問題**：Transformer 在各大機器翻譯任務上的 BLEU 表現與各組件消融實驗結果為何？

**直覺**：想像你在開發一個大型 AI 專案（類似你獲得國科會大專生研究計畫時的經驗），你必須透過「消融實驗（Ablation Study）」來證明自己加的每一模組（如 Graph Embedding）都不是多餘的。這就像你在調校圖神經網路時，把層數、聚合函數或 dropout 一個一個拿掉或修改，看準確率（Accuracy）會怎麼掉。不過，機器學習的消融實驗沒辦法像數學證明那樣完美隔離所有變因，因為超參數之間常常會互相影響（補充）。

**正式說明**：在機器翻譯評估中，我們採用雙語評估下（BLEU，Bilingual Evaluation Understudy）分數來衡量模型輸出與參考譯文之間的字面相似度。根據實驗結果，大模型在 WMT 2014 英語對德語（English-to-German, EN-DE）任務上創下了 28.4 的 BLEU 新紀錄，而在英語對法語（English-to-French, EN-FR）任務上則達到了 41.8 的 BLEU 分數 (p.8)。為了評估架構中各組件的影響，研究團隊對基本模型（Base model）進行了消融實驗，調整了注意力頭數 $h$、鍵與值維度 $d_k, d_v$，以及 dropout 率 $P_{drop}$ 等超參數，並透過 dev 集（newstest2013）的困惑度（Perplexity, PPL）與 BLEU 分數來觀察效能變化 (p.9)。

**例子**：假設我們在基礎模型中將注意力頭數 $h$ 從 8 改為單頭（$h=1$），在保持總運算量不變的情況下，其開發集上的 BLEU 分數會下降 0.9；而當我們將鍵的大小 $d_k$ 縮小（例如從 64 減至 16 或 32 時），模型辨識鍵與值相容性的能力變差，導致模型品質顯著下滑 (p.9)。這就像你在設計異質圖神經網路時，如果把特徵投影的維度壓得太小，圖節點之間的語意訊息就會遺失。

**常見誤解**：初學者常以為消融實驗中「把模型改大就一定能無條件獲得更好的泛化能力」，但事實上，如果沒有配合適當的正規化策略（如調整 $P_{drop}$ ），模型很容易在訓練集上過擬合（Overfitting），導致驗證集表現下降。另一個誤解是認為 BLEU 分數愈高就代表語意絕對完美，但 BLEU 本質上只基於 n-gram 的精確度匹配，無法完全捕捉深層語意（補充）。

**小結**：• 透過在 WMT 2014 機器翻譯任務上的測試，Transformer 的大模型（Transformer (big)）在 EN-DE 與 EN-FR 分別創下了 28.4 與 41.8 的 BLEU 新高紀錄 (p.8)。• 消融實驗證實，過少或過多的注意力頭數、以及縮小金鑰維度 $d_k$ 均會負面影響模型表現 (p.9)。• 實驗同時證明，適當的 dropout 與夠大的模型規模是避免過擬合與維持高效能的關鍵 (p.9)。

## 8. 英語選言句法分析與結論展望（[p.9](https://arxiv.org/pdf/1706.03762#page=9)）

**本章要回答的問題**：Transformer 是否能成功泛化至結構約束強且長度差異大的句法分析任務？

**直覺**：這就像是一支原本專門在國際田徑賽中奪金的短跑代表隊，當人們懷疑他們只能跑直線時，教練直接派他們去挑戰充滿高度技術性與嚴格欄架規範的跨欄比賽（英語選言句法分析，English Constituency Parsing），結果發現他們不僅能適應，還能跳出極佳的成績（p.9）。不過，這個比方不完全成立的地方在於，田徑隊轉換項目需要大幅更改訓練菜單，但 Transformer 幾乎不需要針對任務做特殊架構修改，僅僅調整了超參數便能跨界（補充）。

**正式說明**：在機器翻譯任務取得突破後，為了驗證 Transformer 的泛化能力（Generalization），作者將其應用於輸出受強烈結構約束且長度顯著大於輸入的句法分析任務（p.9）。在華爾街日報（Wall Street Journal, WSJ）的 Penn Treebank 資料集上，模型配置了 4 層、模型維度 $d_{\text{model}} = 1024$，在僅使用 4 萬句的訓練資料下（WSJ only, discriminative），取得了 91.3 的 F1 分數（p.10, Table 4）。而在使用包含約 1700M 句的高信心半監督（Semi-supervised）語料庫時，F1 分數更提升至 92.7（p.9, p.10）。

**例子**：想像一個長度為 $n$ 的句子輸入模型，其產生的解析樹輸出長度通常會大於 $n$，且每個括號與句法標籤都必須嚴格對應（如 NP, VP 等結構約束）。當模型在推論（Inference）階段時，將最大輸出設定為輸入長度加 300，並使用 beam size 為 21 與長度懲罰 $\alpha = 0.3$，就能成功輸出結構完整的句法樹（p.9, p.10）。

**常見誤解**：初學者常以為 Transformer 只能處理輸入與輸出長度相近的翻譯任務，且離開了大規模平行語料就無法運作。事實上，它在僅有 4 萬句的小規模資料集（WSJ only）上，就能打敗許多傳統的統計與循環神經網路解析器（p.10）。

**小結**：
- Transformer 不僅能做機器翻譯，也能成功泛化至結構約束強的句法分析任務。
- 即使在小規模資料集（WSJ only）的訓練環境下，4 層的 Transformer 依然展現出強大的競爭力。
- 透過半監督學習擴充語料後，模型的 F1 分數可進一步提升至 92.7（p.10）。

## 術語表

| English | 中文 | 定義 |
|---|---|---|
| Transformer | Transformer | 一種完全基於注意力機制而無循環或卷積的新型序列轉換網路架構。 |
| Encoder | 編碼器 | 將輸入符號序列對應映射為連續表示序列的網路堆疊結構。 |
| Decoder | 解碼器 | 根據編碼器輸出逐個元素自迴歸地產生輸出序列的網路堆疊結構。 |
| Self-Attention | 自注意力 | 關聯單一序列不同位置以計算該序列內部表示的注意力機制。 |
| Multi-Head Attention | 多頭注意力 | 將查詢、鍵、值進行多次不同線性投影後並行執行注意力計算的機制。 |
| Scaled Dot-Product Attention | 縮放點積注意力 | 以查詢和鍵的點積除以平方根作為縮放因子並透過 softmax 取得權重的機制。 |
| Positional Encoding | 位置編碼 | 注入序列中符號相對或絕對位置資訊以補償無循環與卷積特性的向量。 |
| Position-wise Feed-Forward Networks | 位置前饋網路 | 對每個位置分別且相同應用的帶有 ReLU 啟動函數的雙層線性轉換網路。 |
| Residual Connection | 殘差連接 | 將子層輸入與輸出相加並進行層歸一化的結構。 |
| Layer Normalization | 層歸一化 | 對神經網路各層特徵進行正規化以加速收斂與提升穩定性的技術。 |
| Label Smoothing | 標籤平滑 | 訓練時降低模型過度自信、提高準確率與 BLEU 分數的正規化方法。 |
| BLEU | BLEU 評分 | 評估機器翻譯文字品質與人類參考翻譯接近程度的指標。 |

## 自我測驗

1. 在 Transformer 的自注意力機制中，為什麼當鍵向量的維度 $d_k$ 很大時，必須在計算點積後除以 $\sqrt{d_k}$？（[p.1](https://arxiv.org/pdf/1706.03762#page=1)）
   - (A) 為了防止點積數值過大，導致 softmax 函數進入梯度極小的飽和區
   - (B) 為了增加模型的參數總量以提升模型的擬合能力
   - (C) 為了將輸入序列的長度強制對齊到固定的維度大小
   - (D) 為了消除殘差連接所帶來的數值爆發與不穩定性
2. 在 Transformer 的編碼器與解碼器架構中，關於殘差連接（Residual Connection）與層正規化（Layer Normalization）的結合方式，下列敘述何者正確？（[p.3](https://arxiv.org/pdf/1706.03762#page=3)）
   - (A) 模型先對輸入進行層正規化後再相加殘差連接，即 Sublayer(LayerNorm(x)) + x
   - (B) 模型先將子層輸出與輸入相加進行殘差連接，隨後再對其結果進行層正規化，即 LayerNorm(x + Sublayer(x))
   - (C) 殘差連接僅應用於解碼器的第三個子層，編碼器則不需要任何殘差連接
   - (D) 為了容納不同長度的句子，每一層的輸出維度 d_model 會隨著層數遞增
3. 在縮放點積注意力機制（Scaled Dot-Product Attention）中，為什麼當鍵的維度 $d_k$ 較大時，必須將查詢與鍵的點積除以 $\sqrt{d_k}$？（[p.4](https://arxiv.org/pdf/1706.03762#page=4)）
   - (A) 為了把矩陣乘法的輸出維度縮減回與輸入相同的 $d_{\text{model}}$ 維度大小
   - (B) 為了防止點積結果過大，導致 Softmax 函數進入梯度極小的飽和區
   - (C) 為了增加模型在多個表示子空間中的平行化運算能力
   - (D) 為了確保查詢與鍵的隨機變數均值從 1 調整回 0
4. 如果在 Transformer 的輸入端完全不加入位置編碼（Positional Encoding），會對模型的運作與輸出造成什麼影響？（[p.5](https://arxiv.org/pdf/1706.03762#page=5)）
   - (A) 模型將無法區分詞彙的先後順序，導致「我打你」和「你打我」在自我注意力計算中産生完全相同的表徵與結果。
   - (B) 模型的訓練速度會大幅加快，因為減少了矩陣相加的計算量，且不影響最終的翻譯準確率。
   - (C) 模型會自動將詞嵌入矩陣視為序列順序，完全不會影響句法結構的解析。
   - (D) 前饋網路（FFN）會自動補償遺失的順序資訊，因此模型依然能完美學習長距離依賴。
5. 當我們在處理一個序列長度 $n$ 遠大於表示維度 $d$（即 $n > d$）的超長文本時，關於自我注意力機制（Self-Attention）與循環層（Recurrent Layer）的運算效能表現，下列敘述何者正確？（[p.6](https://arxiv.org/pdf/1706.03762#page=6)）
   - (A) 自我注意力的每層計算複雜度 $O(n^2 \cdot d)$ 在此情況下會比循環層的 $O(n \cdot d^2)$ 更具有計算效率優勢。
   - (B) 循環層的序列操作數為 $O(n)$，因此在平行化訓練上始終優於自我注意力機制。
   - (C) 自我注意力的每層計算複雜度 $O(n^2 \cdot d)$ 會變得很巨大，此時若不採用限制鄰居大小等方法，其計算成本會超越傳統循環層。
   - (D) 自我注意力機制的最大路徑長度會隨著序列長度 $n$ 增加而變成 $O(n)$，因此失去了常數路徑的優勢。
6. 關於 Transformer 在訓練階段採用的學習率（Learning rate）調整策略與正規化方法，下列敘述何者正確？（[p.7](https://arxiv.org/pdf/1706.03762#page=7)）
   - (A) 學習率在訓練全程保持固定不變，以確保梯度下降的穩定性。
   - (B) 學習率在前 4000 步採線性增加，之後隨著訓練步數增加而按反比遞減。
   - (C) 標籤平滑（Label Smoothing）的主要目的是讓模型對其預測結果保持絕對的確信，藉此降低困惑度。
   - (D) 殘差 Dropout 僅應用在解碼器的輸出層，不影響編碼器與嵌入層的加總。
7. 根據 Transformer 的消融實驗結果（Table 3），若在維持總運算量不變的前提下，將注意力頭數（h）從原先的 8 減少為單頭（h=1），對模型在開發集上的翻譯表現會產生什麼影響？（[p.8](https://arxiv.org/pdf/1706.03762#page=8)）
   - (A) BLEU 分數會顯著下降（約 0.9），顯示多頭機制有助於不同表示子空間的資訊萃取
   - (B) BLEU 分數會顯著上升，因為單頭注意力機制的計算參數較少且不易過擬合
   - (C) BLEU 分數完全不會改變，因為總運算量保持不變
   - (D) BLEU 分數會上升，因為單頭專注於單一子空間時可以學得更深
8. 關於 Transformer 模型在英語選言句法分析任務上的表現與設定，下列敘述何者正確？（[p.9](https://arxiv.org/pdf/1706.03762#page=9)）
   - (A) Transformer 無法處理輸出長度大於輸入長度的任務，因此在句法分析上表現極差。
   - (B) 在僅使用 WSJ 4萬句訓練資料的小規模設定下，4層的 Transformer 依然能超越部分傳統解析器。
   - (C) 為了適應句法分析的強烈結構約束，模型架構必須將自注意力機制全面替換為循環神經網路。
   - (D) 半監督學習設定下，模型不需要任何額外的高信心語料就能直接達到 92.7 的 F1 分數。

### 解答

1. (A) 正確答案是第一個選項。根據隨機過程推導，若 $q$ 與 $k$ 的分量為均值 0、變異數 1 的獨立隨機變數，其點積的變異數為 $d_k$，當 $d_k$ 很大時點積數值會過大，將 softmax 推向梯度極小的區域，因此需透過 $\sqrt{d_k}$ 進行縮放（p.4）。第二個選項對應「增加模型參數」的常見誤解；第三個選項混淆了序列長度對齊；第四個選項則將縮放機制錯誤歸因於殘差連接。
2. (B) 正確答案是第二個選項，根據論文描述，每個子層的輸出計算方式為 LayerNorm(x + Sublayer(x))，即先做殘差連接相加再進行層正規化。第一個選項順序顛倒；第三個選項錯誤，因為編碼器與解碼器的所有子層周圍都有殘差連接；第四個選項錯誤，因為所有子層與嵌入層的輸出維度皆固定為 d_model = 512。
3. (B) 正確答案是第二個選項。根據內文第 4 頁的說明，對於較大的 $d_k$ 值，點積會在 magnitude 上變得很大，這會將 Softmax 函數推向具有極小梯度的區域，因此必須透過除以 $\sqrt{d_k}$ 來抵消此影響。第一個選項混淆了維度投影與縮放的目的；第三個選項是多頭注意力（Multi-Head Attention）的作用而非縮放點積本身的主因；第四個選項錯誤，因為點積的均值本來就是 0，調整的是變異數。
4. (A) 正確答案是第一個選項。因為 Transformer 的自我注意力機制是全域且對稱地對所有位置進行對稱計算，本身不包含序列順序的歸納偏置（Inductive Bias）；如果不注入位置編碼，對調詞序後算出的注意力權重與結果會完全相同。第二個選項錯誤，因為拿掉位置編碼雖省去相加，但無法帶來正確的序列理解能力，且會嚴重傷害翻譯品質。第三個選項錯誤，詞嵌入本身只代表語義，不包含絕對或相對位置。第四個選項錯誤，前饋網路是獨立且分別作用於每個位置的（position-wise），無法恢復序列的前後順序關係。
5. (C) 正確答案是第三個選項。根據課文說明，自我注意力的每層計算複雜度為 $O(n^2 \cdot d)$，當序列長度 $n$大於表示維度 $d$ 時，這個平方項會導致計算成本大幅增加，因此論文提到為了改善極長序列的效能，可以限制自我注意力只考慮大小為 $r$ 的鄰居（p.6-7）。第一個選項錯在搞反了 $n$ 與 $d$ 的大小關係（當 $n$ 小於 $d$ 時自我注意力才較快）；第二個選項混淆了「平行化」與「計算複雜度」的概念（循環層序列操作為 $O(n)$，無法平行化）；第四個選項錯誤，自我注意力的最大路徑長度固定為 $O(1)$，並不會隨 $n$ 變成 $O(n)$。
6. (B) 選項 (2) 正確，對應文中公式，學習率在前 warmup_steps（4000 步）線性增加，之後與步數平方根成反比遞減。選項 (1) 錯在學習率是動態調整的而非固定；選項 (3) 錯在標籤平滑反而讓模型學會更保守、不那麼絕對，以避免過擬合；選項 (4) 錯在 Dropout 同時應用於編碼器與解碼器的子層輸出以及嵌入與位置編碼的總和。
7. (A) 根據文獻實驗，單頭注意力比最佳設定（h=8）的 BLEU 差了 0.9，證明瞭多頭機制能讓模型同時關注不同表示子空間的重要性。選項 B、D 錯在誤以為引數少或專注單一空間表現會更好；選項 C 錯在忽略了子空間多樣性對模型表達能力影響。
8. (B) 選項 (1) 正確，對應 p.10 提到即使在 WSJ 僅 4 萬句的訓練集下，4 層 Transformer 表現依然超越了 BerkeleyParser 等傳統模型。選項 (0) 錯誤，因為句法分析的輸出本就顯著大於輸入。選項 (2) 錯誤，Transformer 並未替換為 RNN。選項 (3) 錯誤，半監督學習正是依賴了約 17M 句的額外語料才達到 92.7 F1 分數。

## 延伸閱讀

- Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. arXiv preprint arXiv:1607.06450, 2016.
- Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio. Neural machine translation by jointly learning to align and translate. CoRR, abs/1409.0473, 2014.
- Denny Britz, Anna Goldie, Minh-Thang Luong, and Quoc V. Le. Massive exploration of neural machine translation architectures. CoRR, abs/1703.03906, 2017.
- Jianpeng Cheng, Li Dong, and Mirella Lapata. Long short-term memory-networks for machine reading. arXiv preprint arXiv:1601.06733, 2016.
- Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. Learning phrase representations using rnn encoder-decoder for statistical machine translation. CoRR, abs/1406.1078, 2014.
- Francois Chollet. Xception: Deep learning with depthwise separable convolutions. arXiv preprint arXiv:1610.02357, 2016.
- Junyoung Chung, Çaglar Gülçehre, Kyunghyun Cho, and Yoshua Bengio. Empirical evaluation of gated recurrent neural networks on sequence modeling. CoRR, abs/1412.3555, 2014.
- Chris Dyer, Adhiguna Kuncoro, Miguel Ballesteros, and Noah A. Smith. Recurrent neural network grammars. In Proc. of NAACL, 2016.
- Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, and Yann N. Dauphin. Convolutional sequence to sequence learning. arXiv preprint arXiv:1705.03122v2, 2017.
- Alex Graves. Generating sequences with recurrent neural networks. arXiv preprint arXiv:1308.0850, 2013.
- Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep residual learning for image recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 770–778, 2016.
- Sepp Hochreiter, Yoshua Bengio, Paolo Frasconi, and Jürgen Schmidhuber. Gradient flow in recurrent nets: the difficulty of learning long-term dependencies, 2001.
- Sepp Hochreiter and Jürgen Schmidhuber. Long short-term memory. Neural computation, 9(8):1735–1780, 1997.
- Zhongqiang Huang and Mary Harper. Self-training PCFG grammars with latent annotations across languages. In Proceedings of the 2009 Conference on Empirical Methods in Natural Language Processing, pages 832–841. ACL, August 2009.
- Rafal Jozefowicz, Oriol Vinyals, Mike Schuster, Noam Shazeer, and Yonghui Wu. Exploring the limits of language modeling. arXiv preprint arXiv:1602.02410, 2016.
- Łukasz Kaiser and Samy Bengio. Can active memory replace attention? In Advances in Neural Information Processing Systems, (NIPS), 2016.
- Łukasz Kaiser and Ilya Sutskever. Neural GPUs learn algorithms. In International Conference on Learning Representations (ICLR), 2016.
- Nal Kalchbrenner, Lasse Espeholt, Karen Simonyan, Aaron van den Oord, Alex Graves, and Koray Kavukcuoglu. Neural machine translation in linear time. arXiv preprint arXiv:1610.10099v2, 2017.
- Yoon Kim, Carl Denton, Luong Hoang, and Alexander M. Rush. Structured attention networks. In International Conference on Learning Representations, 2017.
- Diederik Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In ICLR, 2015.
- Oleksii Kuchaiev and Boris Ginsburg. Factorization tricks for LSTM networks. arXiv preprint arXiv:1703.10722, 2017.
- Zhouhan Lin, Minwei Feng, Cicero Nogueira dos Santos, Mo Yu, Bing Xiang, Bowen Zhou, and Yoshua Bengio. A structured self-attentive sentence embedding. arXiv preprint arXiv:1703.03130, 2017.
- Minh-Thang Luong, Quoc V. Le, Ilya Sutskever, Oriol Vinyals, and Lukasz Kaiser. Multi-task sequence to sequence learning. arXiv preprint arXiv:1511.06114, 2015.
- Minh-Thang Luong, Hieu Pham, and Christopher D Manning. Effective approaches to attention-based neural machine translation. arXiv preprint arXiv:1508.04025, 2015.
- Mitchell P Marcus, Mary Ann Marcinkiewicz, and Beatrice Santorini. Building a large annotated corpus of english: The penn treebank. Computational linguistics, 19(2):313–330, 1993.
- David McClosky, Eugene Charniak, and Mark Johnson. Effective self-training for parsing. In Proceedings of the Human Language Technology Conference of the NAACL, Main Conference, pages 152–159. ACL, June 2006.
- Ankur Parikh, Oscar Täckström, Dipanjan Das, and Jakob Uszkoreit. A decomposable attention model. In Empirical Methods in Natural Language Processing, 2016.
- Romain Paulus, Caiming Xiong, and Richard Socher. A deep reinforced model for abstractive summarization. arXiv preprint arXiv:1705.04304, 2017.
- Slav Petrov, Leon Barrett, Romain Thibaux, and Dan Klein. Learning accurate, compact, and interpretable tree annotation. In Proceedings of the 21st International Conference on Computational Linguistics and 44th Annual Meeting of the ACL, pages 433–440. ACL, July 2006.
- Ofir Press and Lior Wolf. Using the output embedding to improve language models. arXiv preprint arXiv:1608.05859, 2016.
- Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. arXiv preprint arXiv:1508.07909, 2015.
- Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv preprint arXiv:1701.06538, 2017.
- Nitish Srivastava, Geoffrey E Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. Dropout: a simple way to prevent neural networks from overfitting. Journal of Machine Learning Research, 15(1):1929–1958, 2014.
- Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston, and Rob Fergus. End-to-end memory networks. In C. Cortes, N. D. Lawrence, D. D. Lee, M. Sugiyama, and R. Garnett, editors, Advances in Neural Information Processing Systems 28, pages 2440–2448. Curran Associates, Inc., 2015.
- Ilya Sutskever, Oriol Vinyals, and Quoc VV Le. Sequence to sequence learning with neural networks. In Advances in Neural Information Processing Systems, pages 3104–3112, 2014.
- Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens, and Zbigniew Wojna. Rethinking the inception architecture for computer vision. CoRR, abs/1512.00567, 2015.
- Vinyals & Kaiser, Koo, Petrov, Sutskever, and Hinton. Grammar as a foreign language. In Advances in Neural Information Processing Systems, 2015.
- Yonghui Wu, Mike Schuster, Zhifeng Chen, Quoc V Le, Mohammad Norouzi, Wolfgang Macherey, Maxim Krikun, Yuan Cao, Qin Gao, Klaus Macherey, et al. Google’s neural machine translation system: Bridging the gap between human and machine translation. arXiv preprint arXiv:1609.08144, 2016.
- Jie Zhou, Ying Cao, Xuguang Wang, Peng Li, and Wei Xu. Deep recurrent models with fast-forward connections for neural machine translation. CoRR, abs/1606.04199, 2016.
- Muhua Zhu, Yue Zhang, Wenliang Chen, Min Zhang, and Jingbo Zhu. Fast and accurate shift-reduce constituent parsing. In Proceedings of the 51st Annual Meeting of the ACL (Volume 1: Long Papers), pages 434–443. ACL, August 2013.

---
由 BiLearn 生成｜gemini:gemini-3.5-flash-lite｜提示詞 v2｜自介 inputs/profile.txt｜2026-12-19T23:42:20