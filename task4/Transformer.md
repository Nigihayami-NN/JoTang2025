### Transformer

1. 注意力机制的分类：

   1. Additive Attention（加性注意力）：使用一个神经网络（通常是单层 MLP）计算 query 和 key 的相似度
   2. Dot-Product Attention（点积注意力）：直接计算query和key的点积作为相似度
   3. Scaled Dot-Product Attention：对点积结果除以根号dk防止梯度消失，Transformer 采用的就是这个注意力机制
   4. Self-Attention（自注意力）：Q, K, V 都来自同一输入序列
   5. Cross-Attention / Encoder-Decoder Attention：Q 来自 decoder，K/V 来自 encoder

   - 现在采用最多的是Scaled Dot-Product Self-Attention

2. 词向量：是将离散的词映射为连续的、低维的实数向量

   - 用词向量是因为计算机无法直接处理文字，只能处理数字，而one-hot独热编码效率低且无语义信息，还会造成维度灾难

3. one-hot编码就是将每个词设置为仅有对应位置为1，其余位置全为0的高维向量，也就是假设词汇表有 10,000 个词，则每个词表示为一个 10,000 维的向量，其中只有一个位置是 1，其余是 0

   - 维度灾难：因为词汇表通常很大，而相应的向量为度也就很高，矩阵运算开销巨大，最终造成内存爆炸

4. Word2Vec提供了CBOW（Continuous Bag-of-Words Model）模型和Skip-Gram模型：![](https://i-blog.csdnimg.cn/blog_migrate/0d314dced5fe051f9814414f7ad0164d.jpeg)

   - CBOW根据某个词前面的C个词或者前后C个连续的词，来计算某个词出现的概率；Skip-Gram根据某个词，然后分别计算它前后出现某几个词的各个概率
   - 训练过程（以CBOW为例）：
     - Input layer输出层：是上下文单词的one hot。假设单词向量空间的维度为V，即整个词库corpus大小为V，上下文单词窗口的大小为C
     - 假设最终词向量的维度大小为N，则图中的权值共享矩阵为W。W的大小为 V ∗ N ，并且初始化
     - 假设语料中有一句话"我爱你"。如果我们现在关注"爱"这个词，令C=2，则其上下文为"我",“你”。模型把"我" "你"的onehot形式作为输入。易知其大小为1 ∗ V 1*V1∗V。C个1*V大小的向量分别跟同一个V ∗ N 大小的权值共享矩阵W相乘，得到的是C个1 ∗ N 大小的隐层hidden layer。
     - C个1 ∗ N 大小的hidden layer取平均，得到一个1 ∗ N 1*N1∗N大小的向量，即图中的Hidden layer
     - 输出权重矩阵W’为N ∗ V ，并进行相应的初始化工作。
     - 将得到的Hidden layer向量 1 ∗ N 与W’相乘，并且用softmax处理，得到1 ∗ V 的向量，此向量的每一维代表corpus中的一个单词。概率中最大的index所代表的单词为预测出的中间词。
     - 与ground truth中的one hot比较，求loss function的的极小值。

5. 位置编码

   - Transformer完全基于注意力机制，而注意力机制只关心词与词之间的相关性，不关心词在句子里的顺序
   - 分类：
     - 绝对位置编码：为序列中的每个位置分配一个唯一的编码，直接反映元素在序列中的绝对位置
     - 相对位置编码：以两个词之间的相对距离编码
     - 可学习的位置编码：以位置向量作为参数，随训练更新，类似于词嵌入
   - 常用的位置编码：
     - 可学习的绝对位置编码：简单有效但最大长度固定
     - 标准位置编码：通过交替sin和cos函数创建![](https://latex.csdn.net/eq?PE_%7B%28pos%2C2i&plus;1%29%7D%20%3D%20cos%5Cleft%20%28%20%5Cfrac%7Bpos%7D%7B10000%5E%7B%5Cfrac%7B2i%7D%7Bd_%7Bmodel%7D%7D%7D%7D%20%5Cright%20%29),![](https://latex.csdn.net/eq?PE_%7B%28pos%2C2i%29%7D%20%3D%20sin%5Cleft%20%28%20%5Cfrac%7Bpos%7D%7B10000%5E%7B%5Cfrac%7B2i%7D%7Bd_%7Bmodel%7D%7D%7D%7D%20%5Cright%20%29)
     - 旋转位置编码：在相对位置的基础上加上旋转矩阵

6. 层归一化

   - 层归一化是对单个样本的所有特征维度做归一化
   - 原因：
     - 稳定训练：Transformer 层数深，梯度容易爆炸或消失，LayerNorm 缓解此问题
     - 加速收敛：使每层输入分布更稳定
   - 层归一化和批归一化区别：
     - 层归一化针对特征维度，而批归一化针对批量维度（对一个 batch 中所有样本的同一维）
     - 层归一化不依赖batchsize而批归一化依赖
     - 层归一化常用于NLP而批归一化常用于CV

7. 掩码

   - 在 Decoder 的 Self-Attention 中，禁止当前位置看到未来词防止提前预知，防止信息泄露，模型作弊

8. 束搜索

   - LLM在每一步输出都是整个词表的概率分布

9. BERT

   - 双向：BERT同时使用所处理词的左右两侧的信息来预测
   - 预训练任务：
     - before：（预测模型——单向，局限）
       - 基于特征：对每个下游网络，构建一个RNN神经网络，把预训练好的代表（词嵌入等）和输入作为额外的特征一起输入模型
       - 基于微调：预训练的权重根据新的数据集微调
     - now：
       - 带掩码的语言模型（MLM）：随机地将输入句子中15%的词语用 `[MASK]` 标记替换，或80%的时间替换为 `[MASK]`，10%的时间替换为一个随机的词，10%的时间保持不变，语序模型看左右的信息，类似于做完形填空
       - 下一个句子预测（NSP），判断提供的句子在原文中是否相邻
   - 输入嵌入：
     - 词嵌入：将每个词转换为固定维度的向量
     - 段嵌入：是一个学习到的向量，用于区分句子，对于句子A的所有词，段嵌入都是同一个向量；对于句子B的所有词，段嵌入都是另一个向量
     - 位置嵌入：由于transformer本身不具备感知词序的能力，所以需要额外加入位置信息
     - 词嵌入是基础，提供词的语义信息；段嵌入则是因为BERT与训练任务中的NSP和很多下游任务涉及两个句子，模型需要知道词属于哪个句子；语言的含义严重依赖词序，所以需要位置嵌入
   - 和transformer的区别：BERT 仅使用了 Transformer 的编码器部分，并用独特的预训练任务，使其成为一个强大的语言表征模型
     - 训练方式：transformer针对特定任务直接进行训练，输入源语言序列，输出目标语言序列；而BERT分预训练和微调两个阶段
     - transformer输入一个序列，输出另一个序列；BERT输入一个或两个文本片段，输出一个融合了上下文信息的向量序列
     - transformer整体上是单向的，而BERT深度双向
   - 架构和原理：
     - 架构：是一个多层双向transformer编码器，通过在大规模无标注文本上预训练来学习一个强大的语言模型，然后可以用一个预训练好的BERT模型，通过简单的微调，来适应各种下游NLP任务
     - 原理：BERT先将文本转换为一种富含信息的数值向量也就是输入嵌入，然后用时通过掩码语言模型和下一句预测进行学习，同时理解上下文含义和句子之间关系，最后通过微调适配任务

   







参考资料（还没读完qwq）:

1. [超级好但暂时没懂……]([一文通透位置编码：从标准位置编码、复数、欧拉公式到旋转位置编码RoPE(含其推导与代码实现)-CSDN博客](https://blog.csdn.net/v_JULY_v/article/details/134085503?ops_request_misc=%7B%22request%5Fid%22%3A%227e80dc94fded2390cd35200c06773256%22%2C%22scm%22%3A%2220140713.130102334..%22%7D&request_id=7e80dc94fded2390cd35200c06773256&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~top_click~default-2-134085503-null-null.142^v102^pc_search_result_base8&utm_term=位置编码&spm=1018.2226.3001.4187))
2. [另一个角度先收藏在此]([一文搞懂Transformer的位置编码-CSDN博客](https://blog.csdn.net/xian0710830114/article/details/133377460?ops_request_misc=%7B%22request%5Fid%22%3A%227e80dc94fded2390cd35200c06773256%22%2C%22scm%22%3A%2220140713.130102334..%22%7D&request_id=7e80dc94fded2390cd35200c06773256&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~baidu_landing_v2~default-5-133377460-null-null.142^v102^pc_search_result_base8&utm_term=位置编码&spm=1018.2226.3001.4187))
3. [BERT讲解](https://www.bilibili.com/video/BV1PL411M7eQ?t=2140.5)