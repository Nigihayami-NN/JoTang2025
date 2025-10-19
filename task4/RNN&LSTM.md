### RNN循环神经网络

- 一般以序列数据为输入，通过网络内部的结构设计有效捕捉序列之间的关系特征,一般也是以序列形式进行输出

- RNN的循环机制使模型隐层上一时间步产生的结果,能够作为当下时间步输入的一部分，对当下时间步的输出产生影响

- 因为RNN结构能够很好利用序列之间的关系,因此针对自然界具有连续性的输入序列,如人类的语言,语音等进行很好的处理

  ![](https://i-blog.csdnimg.cn/blog_migrate/cb8e3acf715caed094883311b14d6156.png)

- 传统RNN内部结构：![](https://i-blog.csdnimg.cn/blog_migrate/302ae02ee74108dc415b7973f73d710e.png)上一时间步的隐层输出和当前时间步的输入拼接在一起形成一个新的张量，一起输入一个全连接层，以tanh为激活函数最终得到当前时间步的输出，然后作为下一时间步的输入和新的输入一起进入结构体

- 传统RNN的优缺点

  - pros：由于内部结构简单,对计算资源要求低,相比RNN变体如LSTM和GRU模型参数总量少了很多,在短序列任务上性能和效果都表现优异
  - cons：传统RNN在解决长序列之间的关联时表现很差,原因是在进行反向传播的时候,过长的序列导致梯度的计算异常,发生梯度消失或爆炸。在递归神经网络中，获得小梯度更新的层会停止学习—— 那些通常是较早的层。 由于这些层不学习，RNN会忘记它在较长序列中以前看到的内容，因此RNN只具有短时记忆。而梯度爆炸则是因为计算的难度越来越复杂导致。

### LSTM长短时记忆网络

- LSTM结构与RNN结构类似，但是用了不用的隐层函数，可以一定程度上解决梯度消失和梯度爆炸这两个问题，但计算复杂度高，需要大量的数据训练![](https://i-blog.csdnimg.cn/blog_migrate/0ec26f5e7ee914ea98d6a4ee0f2d8014.png)
  - σ表示的Sigmoid 激活函数与 tanh 函数类似，不同之处在于 sigmoid 是把值压缩到0~1 之间而不是 -1~1 之间。这样的设置有助于更新或忘记信息,因为记忆能力有限，需要记住重要的，忘记次要的
- 三种门结构
  - 遗忘门：忘记门会读取上一个输出![](https://latex.csdn.net/eq?h_%7Bt-1%7D)当前输入![](https://latex.csdn.net/eq?x_%7Bt%7D)，做一个Sigmoid 的非线性映射，然后输出一个向量![](https://i-blog.csdnimg.cn/blog_migrate/b307b69d7be3789549d56712d65182f9.gif)(该向量每一个维度的值都在0到1之间，1表示完全保留，0表示完全舍弃，最后与细胞状态相乘.![](https://i-blog.csdnimg.cn/blog_migrate/2e697db05c0f6ba33a33b6933f8b1a18.png)准确的说，权值Wf其实不共享：![](https://latex.csdn.net/eq?f_%7Bt%7D%3D%5Csigma%5Cleft%28W_%7Bf_h%7D%20h_%7Bt-1%7D&plus;W_%7Bf_x%7D%20x_%7Bt%7D&plus;b_%7Bf%7D%5Cright%29)
  - 输入门：分为两个部分，sigmoid层称“输入门层”决定什么值我们将要更新，tanh层创建一个新的候选值向量![\tilde{C}_{t}](https://latex.csdn.net/eq?%5Ctilde%7BC%7D_%7Bt%7D)，会被加入到状态中![](https://i-blog.csdnimg.cn/blog_migrate/399749776a03b6551922b9d1738e3dfe.png)同样，权值w不共享，实际为![](https://i-blog.csdnimg.cn/blog_migrate/9cfe4d4d9ef098a5dd82c87bfb39e81a.gif),![](https://i-blog.csdnimg.cn/blog_migrate/c625bd1628a4a6b09bcb97f5d33992f1.gif)
  - 细胞状态：旧状态与![f_{t}](https://latex.csdn.net/eq?f_%7Bt%7D)相乘，丢弃掉我们确定需要丢弃的信息，接着加上![i_{t} * \tilde{C}_{t}](https://latex.csdn.net/eq?i_%7Bt%7D%20*%20%5Ctilde%7BC%7D_%7Bt%7D)得到新的候选值，根据决定的更新每个状态的程度进行变化![](https://i-blog.csdnimg.cn/blog_migrate/d4be9a204472f0fd5fe762a2f40a0541.png)
  - 输出门：运行一个sigmoid层来确定细胞状态的哪个部分将输出出去，然后把细胞状态通过tanh进行处理（得到一个在-1到1之间的值）并将它和sigmoid门的输出相乘，最终仅仅会输出确定输出的那部分![](https://i-blog.csdnimg.cn/blog_migrate/8289b41615409092666db6ffdf594ffc.png)