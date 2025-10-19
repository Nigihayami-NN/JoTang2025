## Machine Learning

整体流程：![](https://i-blog.csdnimg.cn/blog_migrate/10cb10929ab3a11954d110c1eca504fb.png)

### 数据预处理

- 数据清洗，转换，聚合，抽样，规约（unknown）

1.  数据清洗——主要处理的是**缺失值**、**异常值**和**重复值**。所谓清洗，是对数据集通过丢弃、填充、替换、去重等操作。达到去除异常、纠正错误、补足缺失的目的。

   - 缺失值处理——丢弃，补全，真值替换，特征选择（判断带有缺失值的字段对于模型的影响非常小）

     - 先查看哪些列有损失：

       ~~~
       data.info()
       ~~~

       丢弃：

       ~~~
       data.dropna()
       ~~~

​		      补全：统计法：用均值，中位数，中数（分类型）

- ~~~
  均值：fill_mean_data_1 = missing_data.fillna(missing_data.mean())
  或sklearn：fill_model = Imputer(missing_values='NaN',strategy ="mean",axis=0)
  ~~~

  - 异常值

    - 使用箱型图看：

    - ~~~
      df.boxplot()
      ~~~

    - 使用Z-score查看

    - ~~~
      df_zscore = df.copy()
      	for col in df.columns:
      	    z_score = (df[col]-df[col].mean()) / df[col].std()
      	    #(值 - 均值) / 标准差
      	    print(z_score)
      	    df_zscore[col] = z_score.abs() > 2 
      	    # Z-score标准化得分一般大于2.2，就是相对异常的表现值，这里阈值为2
      df_zscore
      删除：df[df_zscore["身高"]== False]
      ~~~

  - 重复值

- 数据集成：数据挖掘的数据往往在不同的数据源中存储,数据集成就是将多个数据源的数据存储在同一数据仓库的过程,有可能会存在匹配问题,实体识别问题,属性冗余问题,需要将源数据在底层上加以转换提炼和集成

  - 实体识别：在不同的源数据中识别出现实世界的实体,任务是统一不同源数据的矛盾
  - 冗余属性识别：分析，检测，删除

- 数据转换：对数据规范化处理，使数据适合数据挖掘的算法

  - 简单函数变换（平方，开方，取对数）

  - 规范化（归一化）：消除数据挖掘的多个评价模型之间的量纲和取值范围的影响,将其标准化处理,将数据按照比例进行缩放,使之落入一个特定区域

    - 离差标准化![](https://i-blog.csdnimg.cn/blog_migrate/7dabd09f4242f35f9d300fbf150ea807.png)
    - 标准差标准化![](https://i-blog.csdnimg.cn/blog_migrate/4176dd6b75ccf722fff11201b538f426.png)

  - 离散化

    - 等宽法：将属性值域划分相同宽度区间,区间个数有数据本身特点决定

    - ~~~
      d1 = pd.cut(data, k, labels = range(k)) #等宽离散化
      ~~~

    - 等频法：将相同数量记录放在每个区间

    - ~~~
      （没看懂。。。
      w = [1.0*i/k for i in range(k+1)]
      w = data.describe(percentiles = w)[4:4+k+1] #使用describe函数自动计算分位数
      w[0] = w[0]*(1-1e-10)
      d2 = pd.cut(data, w, labels = range(k))
      ~~~

    - 一维聚类：首先将连续的属性的值用聚类算法(如K-Means算法)进行聚类,然后将聚类得到的簇进行处理,合并到一个簇的连续属性值做同一标记

  - 属性构造：为了提取更有用的信息,我们需要利用已有属性构造新的属性,并加入到现有属性集合中

- 数据归约：数据规约可以产生更小但保持原数据完整性的新数据集,在规约后的数据集上进行分析和挖掘将更有效率.

  - 属性规约：通过属性合并来创建新维度

  - ~~~
    #主成分分析 降维
    import pandas as pd
    
    #参数初始化
    inputfile = '../data/principal_component.xls'
    outputfile = '../tmp/dimention_reducted.xls' #降维后的数据
    
    data = pd.read_excel(inputfile, header = None) #读入数据
    
    from sklearn.decomposition import PCA
    
    pca = PCA()
    pca.fit(data)
    pca.components_ #返回模型的各个特征向量
    pca.explained_variance_ratio_ #返回各个成分各自的方差百分比
    
    #n_components为算法中保留的主成分个数,也就是保留下来的特征个数n,int或者string,缺省时所有的成分保留,n_components=1,将把原始数据维度降到1,n_components=‘mle’,自动选取特征个数,使得满足所要求的的方差百分比.
    #copy类型为bool,默认为True,表示是否将原始数据复制一份,默认对原始数据不会有任何改变.
    whiten类型为bool,默认为False,白化,使得每个特征具有相同的方法.
    ~~~

  - 数值规约：通过选择替代的,较小的数据来减少数据量,包括有参数方法和无参数方法

### 模型构建

1. 选择合适的神经网络

   ![](https://i-blog.csdnimg.cn/blog_migrate/6c87d9b44dc8dbad804d1a22060b7f2b.png)

   - 线性回归（更多是多变量回归）：![](https://i-blog.csdnimg.cn/blog_migrate/6762b697413e2ba74ad2a38e3f2df68f.jpeg)

     - 建模关系不复杂，对异常值敏感

   - 多项式回归：![](https://i-blog.csdnimg.cn/blog_migrate/d7065b4d47fe10dde22e44f7f6b1b9fd.jpeg)

     - 非线性可分数据，需要一些数据的先验知识才能选择最佳指数，选择不当易过拟合

   - 岭回归（ridge regression）：![](https://i-blog.csdnimg.cn/blog_migrate/cd519a931903a731ae964350ca22cb16.jpeg)

     - 解决高共线性问题（一个变量改变时另一个变量随之改变)

   - Lasso回归：![](https://i-blog.csdnimg.cn/blog_migrate/49e497e0bb0a99b14f66262d18ff8abe.jpeg)

     - Lasso回归使用绝对值偏差作为正则化项,类似L1范数稀疏化

   - 弹性网络回归：![](https://i-blog.csdnimg.cn/blog_migrate/cf5c02a7197f5d6964e32dde466124fe.jpeg)

     - 使用了L1和L2正则化，也达到了两种技术的效果,当多个特征和另一个特征相关的时候弹性网络非常有用

   - 决策树——分类回归：

     - ![](https://i-blog.csdnimg.cn/blog_migrate/50203bd838763314e03dd6e42bc2a7fd.png)
     - 另有一篇专属笔记

   - 概率模型——朴素贝叶斯

     - 在给定的一个事件发生的前提下，计算另一件事发生的概率
     - ![](https://i-blog.csdnimg.cn/blog_migrate/352e396a19fc2c60ad5245b11b521d82.png)

   - KNN(K邻近算法)：利用整个数据集作为训练集，遍历整个数据集寻找k个和新实体距离最相似的实体，得到输出值的均值或类

   - 无监督学习

     - K-Means 聚类算法

     - ![](https://i-blog.csdnimg.cn/blog_migrate/144c6c36e66635b77271059d424aba78.png)

       1. 从数据点中随机选择数量与簇的数量相同的数据点，作为这些簇的重心

       2. 计算数据点与各重心之间的距离，并将最近的重心所在的簇作为该数据点所属的簇

       3. 计算每个簇的数据点的平均值，并将其作为新的重心

       4. 重复步骤 2 和步骤 3，直到所有数据点不改变所属的簇，或者达到最大计算步数

     - 层次聚类

       - 从下至上以单个点开始构建聚类，然后以单个聚类结束或从单个聚类开始并分解直到最终形成单个点，常显示为树状图

     - 主成分分析

       - 减少变量维度，去除冗余数据
       - ~~看不懂~~  PCA去除噪声和不重要的特征，将多个指标转换为少数几个主成分，这些主成分是原始变量的线性组合，且彼此之间互不相关，其能反映出原始数据的大部分信息，而且可以提升数据处理的速度。

   - 支持向量机SVM

     - 在线性可分时，在原空间寻找两类样本的最优分类超平面。在线性不可分时，加入松弛变量并通过使用非线性映射将低维度输入空间的样本映射到高维度空间使其变为线性可分，这样就可以在该特征空间中寻找最优分类超平面
     - 使用规则：（**![n](https://latex.csdn.net/eq?n)** **为特征数，![\small m](https://latex.csdn.net/eq?%5Csmall%20m) 为训练样本数**）
       - 如果相较于m而言， 要n大许多，即训练集数据量不够支持我们训练一个复杂的非线性模型，我们选用逻辑回归模型或者不带核函数的支持向量机。
         如果n较小，而且m大小中等，例如  在 1-1000 之间，而  在10-10000之间，使用高斯核函数的支持向量机。
         如果n较小，而m较大，例如  在1-1000之间，而  大于50000，则使用支持向量机会非常慢，解决方案是创造、增加更多的特征，然后使用逻辑回归或不带核函数的支持向量机。
       - 硬间隔:完全分类准确，不能存在分类错误的情况 ; 软间隔:允许一定量的样本分类错误
       - 求解间隔：![](https://i-blog.csdnimg.cn/blog_migrate/b4c7201af0258d746250ddfa0783a386.png)
       - 几何距离：![](https://latex.csdn.net/eq?r%3D%5Cfrac%7B%7Cw%5E%7BT%7Dx_i&plus;b%7C%7D%7B%7C%7Cw%7C%7C%7D%3D%5Cfrac%7By_i%28w%5E%7BT%7Dx_i&plus;b%29%7D%7B%7C%7Cw%7C%7C%7D),优化目标![](https://latex.csdn.net/eq?%5Cunderset%7Bw%2Cb%7D%7Bmax%7D%5Cfrac%7B1%7D%7B%7C%7C%5Chat%7Bw%7D%7C%7C%7D%5C%2C%20%5C%2C%20%5C%2C%5C%2C%20%5C%2C%20%5C%2C%20s.t.%5C%2C%20%5C%2C%20%5C%2C%20y_%7Bi%7D%28%5Chat%7Bw%7D%5E%7BT%7Dx_%7Bi%7D&plus;%5Chat%7Bb%7D%29%5Cgeqslant%201%2C%5C%2C%20%5C%2C%20%5C%2C%20%5Cforall%20i),最大化间隔![](https://latex.csdn.net/eq?%5Cunderset%7Bw%2Cb%7D%7Bmax%7D%5Cfrac%7B2%7D%7B%7C%7Cw%7C%7C%7D%5C%2C%20%5C%2C%20%5C%2C%5C%2C%20%5C%2C%20%5C%2C%20s.t.%5C%2C%20%5C%2C%20%5C%2C%20y_%7Bi%7D%28w%5E%7BT%7Dx_%7Bi%7D&plus;b%29%5Cgeqslant%201%2C%5C%2C%20%5C%2C%20%5C%2C%20i%3D1%2C2%2C...%2Cn)也就是最小化w^2
       - 对偶问题：利用拉格朗日优化：![](https://latex.csdn.net/eq?L%28w%2Cb%2C%5Calpha%20%29%3D%5Cfrac%7B1%7D%7B2%7D%7C%7Cw%7C%7C%5E2-%5Csum_%7Bi%3D1%7D%5E%7Bn%7D%5Calpha_i%5By_i%28w%5ETx_i&plus;b%29-1%5D)
       - 软间隔
         - 线性不可分即指部分训练样本不能满足 ![y_i(w^Tx_i+b)\geqslant 1](https://latex.csdn.net/eq?y_i%28w%5ETx_i+b%29%5Cgeqslant%201) 的条件。由于原本的优化问题的表达式要考虑所有的样本点，在此基础上寻找正负类之间的最大几何间隔，而几何间隔本身代表的是距离，是非负的，像这样有噪声的情况会使整个问题无解——利用松弛变量允许一些点不满足要求：![](https://latex.csdn.net/eq?y_i%28w%5ETx_i&plus;b%29%5Cgeqslant%201-%5Cvarepsilon_i%5C%2C%20%5C%2C%20%5C%2C%20%5C%2C%20%5C%2C%20%5C%2C%20i%3D1%2C2%2C...%2Cn)
       - 核函数：通过一个函数将原始数据映射到高维空间，从而使得数据在高维空间很容易区分

2. 选择合适的损失函数

3. 选择合适的优化器

references:

1. [5种回归模型]([机器学习中的五种回归模型及其优缺点_svr的预测缺点-CSDN博客](https://blog.csdn.net/hwcptbtptp/article/details/82757274?ops_request_misc=&request_id=&biz_id=102&utm_term=机器学习模型选择&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-7-82757274.142))
1. [机器学习全流程]([机器学习入门指南：概念、算法与流程解析-CSDN博客](https://blog.csdn.net/qq_36816848/article/details/115601672?ops_request_misc=%7B%22request%5Fid%22%3A%221700c1e6c5f91ec33daff15b89b6af78%22%2C%22scm%22%3A%2220140713.130102334.pc%5Fall.%22%7D&request_id=1700c1e6c5f91ec33daff15b89b6af78&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~first_rank_ecpm_v1~rank_v31_ecpm-19-115601672-null-null.142^v102^pc_search_result_base8&utm_term=机器学习模型选择&spm=1018.2226.3001.4187))
1. [机器学习：支持向量机（SVM）-CSDN博客](https://blog.csdn.net/qq_42192693/article/details/121164645?ops_request_misc=%7B%22request%5Fid%22%3A%226432fcbddc0e2cde53d4d3513d0cf4ee%22%2C%22scm%22%3A%2220140713.130102334..%22%7D&request_id=6432fcbddc0e2cde53d4d3513d0cf4ee&biz_id=0&utm_medium=distribute.pc_search_result.none-task-blog-2~all~top_positive~default-1-121164645-null-null.142^v102^pc_search_result_base8&utm_term=支持向量机&spm=1018.2226.3001.4187)
1. [支持向量机数学]([【数之道25】机器学习必经之路-SVM支持向量机的数学精华_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV13r4y1z7AG?spm_id_from=333.788.videopod.sections&vd_source=e948dbff5967a61a1fcb54b04b777ad3))

