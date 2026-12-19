# 【機器學習2021】自注意力機制 (Self-attention) (上)

- 來源：https://youtu.be/hYdO9CscNes
- 轉寫方式：transformers openai/whisper-large-v3-turbo（循序長音訊）

[00:00] 好 接下來要講什麼呢 講完了CNN以後 我們要講另外一個常見的NAVOR架構 這個架構叫做SELF ATTENTION 這個SELF ATTENTION想要解決的問題是什麼呢 它想要解決的問題是 到目前為止 我們的NAVOR的Input都是一個項料 不管是在預測YouTube觀看人數的問題上 還是影像處理上 我們的輸入都可以看作是一個向量
[00:33] 然後我們的輸出可能是一個數值 這個是regression 可能是一個類別 這是classification 但假設我們遇到更復雜的問題呢 假設我們說輸入是一排向量呢 而且這個輸入的向量的數目 是會改變的呢 我們剛才在講影像辨識的時候 我還特別跟你強調說 我們假設輸入的影像大小都是一樣 但現在假設我們的輸入會不一樣呢 每次我們model輸入的sequence的數目
[01:05] sequence的長度都不一樣呢 那這個時候應該要怎麼處理 那有什麼樣的例子 是輸入是一個sequence 而且長度會改變的呢 第一個例子是文書處理 假設我們今天要內容的輸入 是一個句子的話 那到每個句子的長度都不一樣 每個句子裡面詞彙的數目都不一樣 如果我們把一個句子裡面的每一個詞彙 都描述成一個向量 有一個向量來表示的話 那我們的model的輸入
[01:35] 就會是一個vector的set 而且這個vector set的大小 每次都不一樣 句子長都不一樣 那你的vector set的大小就不一樣 那有同學可能會問說 那怎麼把一個詞彙表示成一個向量呢 那簡單來說最簡單的做法 是one half的encoding 你就開一個很長很長的向量 這個向量的長度網 跟世界上存在的詞彙的數目是一樣多的 假設英文是十萬個詞彙 就開一個十萬維的向量
[02:06] 每一個維度對應到一個詞彙 Apple就是100 Bag就是010 Cat就是001 以此類推 但是這樣子的表示方法有一個非常嚴重的問題 什麼樣嚴重的問題呢 它假設所有的詞彙彼此之間都是沒有關係的 從這個向量裡面你看不到說 也許Cat跟Dog都是動物 所以它們比較接近 Cat跟Apple一個動物一個植物 所以它們比較不相像 看不出來這件事情 這個項量裡面沒有任何語義的資訊
[02:39] 有另外一個方法叫做Word Embedded Word Embedded就是我們會給每一個詞彙一個項量 而這個項量是有語義的資訊的 如果你把Word Embedded畫出來的話 你會發現所有的動物可能聚整合一團 所有的植物可能聚整合一團 所有的動詞可能聚集這一關等等 那Wall Embedding是怎麼得到的呢 這個就不是今天講課的重點了 如果你有興趣的話 可以看一下以下的錄影 總之你現在在網路上 可以載到一種東西叫做Wall Embedding 這個Wall Embedding會給每一個詞彙一個向量
[03:12] 而一個句子就是一排長度不一的向量 那接下來還有什麼樣的例子 我們需要把一個向量的sequence 當做輸入呢 舉例來說 作業二 一段聲音訊號 其實是一排向量 怎麼說呢 我們會把一段聲音訊號 取一個範圍 這個範圍叫做一個window 把這個window裡面的資訊 描述成一個向量 這個向量就叫做一個rent
[03:44] 在語音上 我們會把一個向量 叫做一個rent 通常這個window的長度 就是25個ms 那怎麼把這麼一個小段的聲音訊號 變成一個frame 變成一個向量呢 這邊就有白白一種做法了 這邊就不無戲講 就是有各式各樣的做法 可以用一個向量來描述 一小段25個ms裡面的語音訊號 然後你未來要描述一整段的聲音訊號 你會把這個window往右移一點
[04:14] 通常移動的大小是10個ms 有人就會問說 為什麼這邊是25 為什麼這個10 這個問題就很難回答 這個古勝先賢幫你調好了 你知道嗎 這個你自己調通常都是比較差 古勝先賢已經把所有的可能都試過了 然後調一個最好的結果 然後就這樣 好 總之一段聲音訊號 你就是用一串向量來表示 而因為每一個window 他們往右移都是移動10個ms
[04:45] 所以一秒鐘的聲音訊號 有幾個向量 有100個 所以一分鐘的聲音訊號就有100乘以60 就有6000個向量 所以語音其實很複雜的 一小段聲音訊號它裡面包含的資訊量 其實是非常可觀的 所以聲音訊號也是一堆向量 還有什麼東西是一堆向量呢 一個graph 一個graph一個圖也是一堆向量 怎麼說呢
[05:16] 我們知道說social network就是一個graph 在social network上面每一個節點就是一個人 然後節點跟節點之間的age就是他們兩個 比如說是不是朋友等等 而每一個節點可以看作是一個向量 你可以拿每一個人的 比如說他的profile裡面的資訊 他的性別 他的年齡 他的工作 他講過的話等等 把這些資訊用一個向量來表示 所以一個social network
[05:46] 一個graph 你也可以看作是一堆的向量所組成的 那還有什麼例子跟Graph有關呢 舉例來說一個分子 它也可以看作是一個Graph 那現在像這種Drug Discovery的應用 非常的受到重視 尤其是在COVID-19這段時間 很多人都期待也許用機器學習 可以在Drug Discovery上面做到什麼突破 那這個時候你就需要把一個分子 當作是你的模型的輸入 而一個分子可以看作是一個gram
[06:19] 分子上面的每一個球就是一個原子 也就是一個向量 那一個原子怎麼用一個向量來表示呢 你可以用one half vector來表示 你可以說氫就是10000 碳就是0100 然後這個氧就是0010 你可以用one half vector來表示每一個原子 那一個分子就是一個gram 它就是一堆向量 那輸出是什麼 我們剛才已經看說輸入是一對向量
[06:51] 它可以是文字 可以是語音 可以是graph 那這個時候我們有可能有什麼樣的輸出呢 有三種可能性 第一種可能性是 每一個向量都有一個對應的label 也就是說當你的模型看到輸入是四個向量的時候 它就要輸出四個label 每個label它可能是一個數值 那就是regression的問題 如果每個label是一個class 那就是一個classification的問題 但是在第一種可能性裡面
[07:23] 輸入跟輸出的長度是一樣的 所以模型不需要去煩惱 要輸出多少的label 輸出多少的scaler 反正輸入是四個向量 輸出就是四個向量 輸入五個向量 輸出就是五個label 這是第一種型別 那什麼樣的application 會用到第一種型別的輸出呢 舉例來說 在文書處理上 假設你今天要做的是 POS tagging POS tagging是什麼呢 POS tagging就是詞性標註
[07:54] 你要讓機器自動決定說 每一個詞彙 它是什麼樣的詞性 它是名詞還是動詞還是形容詞等等 這個任務 其實並沒有很容易 舉例來說 你現在看到一個句子 I saw a soul 這並不是打錯 並不是你看一個看 而是我看到一個句子 這個第二個 soul 當名詞用的時候 它是句子 而不是sentence那個句子 是可以句東西的句子 所以機器要知道說 第一個so是個動詞
[08:25] 第二個so雖然它也是個so 但它是名詞 但是每一個輸入的詞彙 都要有一個對應的輸出的詞性 這個任務就是 輸入跟輸出的長度是一樣的case 這個就是屬於第一個型別的輸出 那如果是語音的話 你可以想想看我們作業二就是這樣子的任務 雖然我們作業二沒有給大家一個完整的sequence 我們是把每一個vector分開給大家了
[08:56] 但是串起來就是一段聲音訊號裡面 有一串vector 每一個vector你都要決定它是哪一個封鈴 也就是哪一個 不知道封鈴是什麼 就是當作音標來看 就是哪一個音標 當然這個不是真正的語音辨識 這是一個語音辨識的簡化板 或者是如果是Social Network的話 就是給一個Graph 給一個Social Network 那你的Machine 你的Model 要決定每一個節點 它有什麼樣的特性 比如說它會不會買某一個商品 這樣我們才知道說
[09:27] 要不要推薦某一個商品給它 所以以上就是舉輸入跟輸出 數目一樣的例子 這是第一種可能的輸出 第二種可能的輸出是什麼 第二種可能的輸出是 我們一整個Sequence 只需要輸出一個label就好 舉例來說 如果是文字的話 我們就說sentiment analysis sentiment analysis是什麼呢 sentiment analysis就是給機器看一段話 然後決定說這段話是正面的還是負面的
[10:00] 那可以想象說這種應用很有用 假設你隔公司開發了一個產品 這個產品上線了 你想要知道網友的評價是怎麼樣 但是你又不可能一折一折網友的留言都去分析 那也許你就可以用這種 Sentiment Analysis的技術 讓機器自動去判讀說 當一則貼文裡面有提到某個產品的時候 它是正面的還是負面的 那就可以知道你的產品 在網友心中的評價怎麼樣 這個是Sentiment Analysis 給一整個句子 只需要一個label 那positive或negative
[10:31] 那這個就是第二類的輸出 那如果是語音的例子的話 在作業室裡面我們會做語者辨認 機器要聽一段聲音 然後決定它是誰講的 這個也是第二種輸出的例子 或者是如果是graph的話 今天你可能想要給一個分子 然後要預測說這個分子 比如說它有沒有毒性 或者是它的清水性如何 這就是給一個graph 輸出一個label 這也是第二個例子 還有第三個可能的輸出
[11:03] 第三個可能的輸出就是 我們不知道應該輸出多少個label 機器要自己決定 應該要輸出多少個label 可能你輸入是n個項量 輸出可能是n'label 為什麼是n'label 機器自己決定 這種任務又叫做sequence to sequence的任務 我們在作業5會有sequence to sequence的作業 所以這個之後我們還會再講
[11:33] 那可以想象說翻譯就是sequence to sequence的任務 因為輸入輸出是不同的語言 他們的詞彙的數目本來就不會一樣多 或者是語音辨識也是真正的語音辨識 也是一個sequence to sequence的任務 輸入一句話然後輸出一段文字 這也是一個sequence to sequence的任務 好那第三種型別之後會講 今天我們只講第一種型別 第二種型別我們有作業式 你可以自己去看看作業式的程式
[12:05] 看看第一種型別的問題是怎麼處理的 因為上課時間有限 所以上課我們今天就先只講第一個型別 也就是輸入跟輸出數目一樣多的狀況 那這種輸入跟輸出數目一樣多的狀況 它又叫做sequence labeling 你要給sequence裡面的每一個項量 都給它一個label 那又怎麼解sequence labeling的問題呢 直覺的想法就是 就跟作業二一樣 我們就拿個
[12:37] Fully Connected Network 然後雖然這個輸入是一個sequence 但我們就各個擊破 不要管它 不要管它是不是一個sequence 各個擊破 把每一個項量 分別輸入到 Fully Connected Network裡面 然後Fully Connected Network 就會給我們輸出 那現在看看 你要做的是Regression還是Classportation 產生正確的對應的輸出 就結束了 但這麼做顯然有非常大的瑕疵 什麼要非常大的瑕疵呢 假設今天是磁性標記的問題
[13:09] 你給G7一個句子 I saw a soul 對Fully Connected Network來說 這個soul跟這個soul完全一模一樣 它們是同一個詞彙 既然Fully Connected Network輸入同一個詞彙 它沒有理由輸出不同的東西 但實際上你期待第一個soul 要輸出動詞 第二個so要輸出名詞 但對內臥來說 它不可能做到 因為這兩個so 明明是一模一樣的 你叫它這個要輸出動詞 這個要輸出名詞
[13:40] 它會非常的固惑 完全不知道要怎麼處理 所以怎麼辦 有沒有可能 讓Fully Connected的內臥 考慮更多的 比如說上下文的 context的資訊呢 這是有可能的 怎麼做 你就把這一個項鍊 前後幾個向量都串起來 一起丟到Fully Connected的內容就結束了 事實上在作業二里面 助教也已經這麼做了 在作業二里面 我們不是隻看一個flat
[14:11] 去判斷這個flat屬於哪一個封擰 也就是屬於哪一個音標 而是看這個flat的前面五個加後面五個 也就是總共看11個flat 來決定它是哪一個音標 所以我們可以給Fully Connected的內容 一整個window的資訊 讓它可以考慮一些上下文的 跟我現在要考慮的這個向量 相鄰的其他向量的資訊 但是這樣子的方法還是有極限 如果是在作業二
[14:42] 其實用這個方法就夠好了 作業二就算是給你sequence的資訊 你考慮整個sequence 你可能也很難再做得更好了 作業二考慮前後五個frame 其實就可以得到很不錯的結果了 所以你要過strong baseline 重點並不在於考慮整個sequence 你就不需要往那個方向想了 用助教現有給你的data 你就可以輕易地過strong baseline 但是如果今天我們有某一個任務 不是考慮一個window就可以解決的 而是要考慮一整個sequence
[15:13] 才能夠解決的話 那要怎麼辦呢 有的人可能會想說 這個還不容易 我就把window開大一點 大到可以把整個sequence蓋住 不就結束了嗎 但是不要忘了 今天Sequence的長度是有長有短的 我剛才有說 我們輸入給我們的model的Sequence的長度 每次可能都不一樣 如果你今天說我真的要開一個window 把整個Sequence蓋住 那你可能要統計一下你的訓練資料 然後看看你的訓練資料裡面
[15:44] 最長的Sequence有多長 然後開一個window 你最長的Sequence還要長 才有可能把整個Sequence蓋住 但是你開個這麼大的window 意味著說你的Fully Connected Network 它需要非常多的引數 那可能不止運算量很大 可能還容易open feeding 所以有沒有更好的方法 來考慮整個input sequence的資訊呢 這就要用到我們接下來 要跟大家介紹的self attention這個技術 那self attention是怎麼運作的呢
[16:16] self attention的運作方式就是 self attention會吃一整個sequence的資訊 然後你input幾個vector 它就輸出幾個vector 比如說你這邊 input一個深藍色的vector 這邊就給你另外一個vector 這邊給一個淺藍色 它就給你另外一個vector 你這邊輸入四個vector 它就output四個vector 這四個vector有什麼特別的地方呢 這四個vector 它們都是考慮一整個sequence以後才得到 等一下我們會講說
[16:46] self attention怎麼考慮一整個sequence的資訊 所以這邊每一個向量 我們特別給它一個 黑色的框框代表說它不是一個普通的向量 它是考慮了整個句子以後才得到的資訊 再把這個有考慮整個句子的向量丟進Fully Connected的內容 然後再來決定說它應該是什麼樣的東西 什麼樣的類別或凹破什麼樣的數字 那你用這個方法如此一來 你這個Fully Connected的內容 它就不是隻考慮一個非常小的範圍或一個小的window
[17:17] 而是考慮整個sequence的資訊 再來決定現在應該要輸出什麼樣的結果 這個就是self-attention self-attention不是隻能用一次 你可以疊加很多次 你可以說我這個self-attention的輸出 透過fully connected network以後 得到fully connected network的輸出 fully connected network的輸出 再做一次self-attention fully connected network再過一次self-attention 再重新考慮一次 整個input sequence的資訊
[17:48] 再丟到另外一個Fully Connected的Network 最後再得到最終的結果 所以你可以把Fully Connected的Network 跟Self Attention交替使用 就是Self Attention 處理整個Sequence的資訊 Fully Connected的Network 專注於處理某一個位置的資訊 然後你可以再用Self Attention 再把整個Sequence的資訊再處理一次 然後交替使用Self Attention 跟Fully Connected的Network 那有關Self Attention 最知名的相關的文章 就是Attention is all you need
[18:21] 在這篇paper裡面 Google提出了Transformer這樣的內臥架構 Transformer就是變形金剛 所以提到這個內臥的時候 我們就會有變形金剛這個形象 在Transformer裡面一個最重要的module Transformer我們今天還不會講到 但我們之後會講到 Transformer裡面一個最重要的module 就是Silver Attention 它就是變形金剛的火種源 這篇paper最厲害的地方 就是它一個霸氣的名字 它大氣的名字就是Attention is all you need 其實像Self Attention這樣的架構
[18:53] 最早我並不會說它是出現在Attention is all you need這樣的paper 因為其實很多更早的paper就有提出過類似的架構 只是不見得叫做Self Attention 比如說叫做Self Matching或者是叫別的名字 不過是Attention is all you need這邊paper 把Self Attention這個module把它發揚光大 那Self Attention是什麼運作的呢 cell of attention的input 它就是一串的vector 這個vector可能是你整個network的input
[19:24] 它也可能是某個heathen layer的output 所以我們這邊不是用x來表示它 我們用a來表示它 代表說它有可能是前面已經做過一些處理 它是某個heathen layer的output input一排a這個向量以後 cell of attention要output另外一排b這個向量 那這個B每一個B都是考慮了所有的A以後才生成出來的 所以我這邊刻意畫了非常非常多的箭頭
[19:54] 告訴你說B1考慮了A1到A4產生的 B2考慮A1到A4產生的 B3 B4也是一樣考慮了整個Input Sequence才產生出來 好那接下來就是要跟大家說明怎麼產生B1這個向量 那你知道怎麼產生B1這個向量以後 你就知道怎麼產生剩下B1 B2 B3 B4剩下的向量 怎麼產生B1這個向量呢 第一個步驟是根據A1
[20:25] 找出這個sequence裡面 跟A1相關的其他向量 我們知道說今天我們要做 Self Attention目的 就是為了要考慮整個sequence 但是我們又不希望把整個sequence 所有的資訊包在一個window裡面 所以我們有一個特別的機制 這個機制是根據A1這個項量 找出說整個很長的sequence裡面 到底哪些部分是重要的 哪些部分跟判斷A1是哪一個label 是有關係的 哪些部分是我們要決定A1的class
[20:57] 決定A1的regression的數值的時候 所需要用到的資訊 每一個項量跟A1的關聯的程度 我們用一個數值叫α來表示 再來的問題就是 這個self-attention的module 怎麼自動決定 兩個向量之間的關聯性呢 你給它兩個向量 A1跟A4 它怎麼決定 A1跟A4有多相關 然後給它一個數值α呢 好那這邊呢 你就需要一個計算attention的模組
[21:30] 這個計算attention的模組呢 它就是拿兩個向量作為輸入 然後它就直接輸出α那個數值 那就可以把α那個數值 當做兩個向量的關聯的程度 那怎麼計算這個α的數值呢 這邊就有各種不同的做法 那比較常見的做法呢 叫做用達誇檔 那達誇檔怎麼做呢 你把輸入的這兩個向量 分別乘上兩個不同的矩陣 左邊這個向量乘上wq這個矩陣
[22:03] 右邊這個向量乘上wk這個矩陣 接下來得到q跟k這兩個向量 那你再把q跟k做達誇檔 就是把它們做element-wise的相乘 再全部加起來以後 就得到 就把Q跟K做達發達以後 得到一個scaler 這個scaler就是α 這是一種計算α的方式 那其實還有其他的計算方式 比如說右邊 有另外一個叫做additive的計算方式 它的計算方法就是 同樣這兩個向量 透過WQWK得到Q跟K
[22:33] 那我們不是把它做達發達 是把它串起來 然後丟到這個過一個activation function 然後再透過一個transform 然後得到alpha 總之有非常不同的方法 可以計算attention 可以計算這個alpha的數值 可以計算這個關聯的程度 但是在接下來的討論裡面 我們都只用左邊這個方法 這也是今日最常用的方法 也是用在transformer裡面的方法 那接下來我們就要講
[23:05] 怎麼計算出這個alpha 這邊我們就快要講到一個段落 那講到一個段落 我們就可以下課 或者是看看大家有沒有問題 總之我們就是用這兩個vector 可以計算出α 接下來怎麼把它套用在 Self Attention裡面呢 那你就要把這邊的A1 去跟這邊的A2 A3 A4 分別都去計算
[23:35] 它們之間的關聯性 也就是去計算他們之間的α 那怎麼做呢 你把A1乘上WQ得到Q1 那這個Q有一個名字 我們叫做Query 它就像是你搜尋引擎的時候 去搜尋相關文章的問題 就要搜尋相關文章的關鍵字 所以這邊叫做Query 然後接下來 A2 A3 A4 你都要去把它乘上WK得到K這個Vector
[24:06] k這個vector有一個名字叫做key 你把queryQ1跟keyK2算inner product就得到α 我們這邊用α1、2來代表說 query是1提供的,key是2提供的時候 1跟2它們之間的關聯性 這個我們用α1、2來表示 α這個關聯性也有一個稱號叫做attention的score 叫做attention的分數
[24:36] 那Q1跟K2 也就是A1跟A2 計算出他們的attention的分數 計算出他們的關聯性以後 接下來也要跟A3 A4來計算 那怎麼跟A3 A4計算呢 你就把A3乘上WK得到K3 得到另外一個key A4乘上WK得到K4 得到另外一個key 然後你再把K3這個key 跟Q1這個query 做inner product 得到1跟3之間的關聯性 得到1跟3的attention 你把K4跟Q1做大發達
[25:07] 得到α14 得到1跟4之間的關聯性 你就把A1去計算 它跟A2 A3 A4的關聯性 這個關聯性用attention scoreα來表示它 那其實一般在實作的時候 Q1也會跟自己算關聯性 所以你也會把A1乘上WK得到K1 把Q1跟K1去計算它的關聯性 自己跟自己計算的關聯性 自己跟自己計算關聯性這件事情有多重要 你可以自己在做座位的時候試試看看
[25:38] 這件事情的影響大不大 我們計算出A1跟每一個向量的關聯性以後 接下來這邊會做一個solvemax 這邊有點有這邊這個solvemax 跟分類的時候的那個solvemax是一模一樣的 我們就把這邊的α全部乘上exponential 然後再把Exponential的值全部加起來做Normalize 得到AlphaPine 所以Softmax的輸出就是一排AlphaPine
[26:09] 所以本來有一排Alpha透過Softmax就得到AlphaPine 那你可能會問說 這邊為什麼要用Softmax 剛才你說這個分類用Softmax 你說有一串道理只是沒有講而已 那這邊有道理嗎 這邊就沒有什麼道理 這邊你不一定要用Softmax 你可以用別的東西 也沒問題 比如說有人嘗試過說 做個RELU 把這邊通通做個RELU 那結果發現還比Softmax好一點 所以這邊你不一定要用Softmax
[26:40] 這邊你要用什麼Activation Function都行 你高興就好 你可以試試看 Softmax是最常見的 那你可以自己試試看看 能不能釋出比Softmax更好的結果 那得到這個AlphaPoint以後 接下來呢 得到這個AlphaPoint以後 接下來 我們就要根據這個alpha pi 去抽取出這個sequence裡面重要的資訊 根據這個alpha 我們已經知道說 哪些向量跟A1是最有關係的
[27:12] 接下來我們要根據這個關聯性 根據這個attention的分數 來抽取重要的資訊 怎麼抽取重要的資訊呢 我們會把A1到A4這邊每一個向量 乘上WB得到新的向量 這邊分別就是用V1 V2 V3 V4來表示 接下來把這邊的V1到V4 每一個向量都去乘上Attention的分數 都去乘上AlphaPine 然後再把它加起來 我們把式子寫在這邊 我們就是把這邊的每一個V都乘上AlphaPine
[27:45] 得到V1 那你可以想見說如果某一個向量 它得到的分數越高 比如說如果A1跟A2的關聯線很強 這個απ得到的值很大 那我們今天在做weighted sum以後 得到的B1的值 就可能會比較接近B2 所以這邊誰的值最大 誰的attention的分數最大 誰的B就會dominate抽出來的結果 所以這邊我們就講了 怎麼從一整個sequence得到B1
