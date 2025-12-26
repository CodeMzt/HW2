

> [!WARNING]
>
> 未经授权禁止传播。
>
> 源仓库
> [HW2](https://github.com/CodeMzt/HW2)

**全程干货！**

*部分参考代码有给注释，这里便不赘述*

# 说明

## 实验说明

本实验的主要内容为：使用一种名为[DistilBERT](https://arxiv.org/abs/1910.01108)的BERT变体来自动识别人们在Twitter上发布文本的情绪状态。

实验基础代码已经在下面给出。你需要保证自己在熟悉了基础代码后，完成以下任务（使用CTRL+F，搜索‘TODO’，可以快速定位任务位置）：

1. 创建一个 `token2idx` 字典，将字符（key）映射为整数（value），用于实现字符级别的标记化操作；
2. 完善提取隐藏层 [CLS] 特征的函数；
3. 使用 Scikit-Learn 库中的不同分类模型对提取的特征进行分类，并比较不同模型的分类效果；
4. 调整模型参数，以训练出更高分类准确率的模型，探讨不同参数设置对模型训练效果的影响；
5. 分析分类错误的样本为什么会被分错，分类正确的样本为什么会被分对（选做）；
6. 生成 5 个对抗样本，尽可能让你的模型无法正确判断其情感类别，并尝试解释其中的原因（选做）。

## 实验要求
- 截止日期：$\text{xxxx.x.x 23:59}$
- 提交内容：源代码、模型参数文件、实验报告
- 报告要求：
    - 内容包括摘要、引言、方法、实验以及总结部分；
    - 4页左右，PDF格式。
    - 如果你在探索中有任何其它发现或想法，也请加入到报告中。

## 补充

这次作业的源代码十分的长，本篇不可能完全写下解析，因此我会跳过我认为比较容易或者不重要的地方，或者和HW1重复的地方（比如数据加载）。一些背景性的介绍我也不会写在这里。

# Part 0 Python补充

参考[Python3 字典 | 菜鸟教程](https://www.runoob.com/python3/python3-dictionary.html)

## 字典

字典是另一种可变容器模型，且可存储任意类型对象。

字典的每个键值 **key=>value** 对用冒号 **:** 分割，每个对之间用逗号(**,**)分割，整个字典包括在花括号 **{}** 中 ,格式如下所示：

```python
d = {key1 : value1, key2 : value2, key3 : value3 }
```

键必须是唯一的，但值则不必。

值可以取任何数据类型，但键必须是不可变的，如字符串，数字。

一个简单的字典实例：

```python
tinydict = {'name': 'runoob', 'likes': 123, 'url': 'www.runoob.com'}
```

##  访问字典里的值

把相应的键放入到方括号中，如下实例:

#### 实例

```python
#!/usr/bin/python3
 
tinydict = {'Name': 'Runoob', 'Age': 7, 'Class': 'First'}
 
print ("tinydict['Name']: ", tinydict['Name'])
print ("tinydict['Age']: ", tinydict['Age'])
```

以上实例输出结果：

```
tinydict['Name']:  Runoob
tinydict['Age']:  7
```

# Part 1 开始作业

略去源代码中给的详细说明

## 字符标记化（Character Tokenization）

要求给出每个字符独一无二的整数标记组成字典。我们自然就想到了ASCII码，将字符作为key，数值作为value。这个部分比较简单，我就不在这里写了。

## 隐藏层提取

### 1. 文本标记化

这是在TODO前面部分的内容，可能没有关注到，但确实对于解决这个TODO有用。

让我们看看这个分词器是如何工作的，让它吃掉我们这个简单的“将文本标记化是自然语言处理的核心任务。”示例文本：

```python
encoded_text = tokenizer(text)
print(encoded_text)
```

```python
{'input_ids': [101, 19204, 6026, 3793, 2003, 1037, 4563, 4708, 1997, 17953,
2361, 1012, 102], 'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]}
```

要开始，我们需要的第一件事是一个处理函数来对我们的示例进行标记化：

```python
def tokenize(batch):
    return tokenizer(batch["text"], padding=True, truncation=True)
```

这个函数将分词器应用到一批示例上；

**注意**，`batch`是一批数据集（Dataset）。

```python
Dataset({
    features: ['text', 'label'],
    num_rows: 16000
})
```

`padding=True`将用零填充示例，使它们的大小与批中最长的示例相同，`truncation=True`将截断示例以符合模型的最大上下文大小。要查看`tokenize()`的运行情况，让我们传递训练集中两个示例组成的一批。

一旦我们定义了一个处理函数，我们就可以用一行代码在语料库中的所有分割中应用它：

```python
emotions_encoded = emotions.map(tokenize, batched=True, batch_size=None)
```

这表示将函数tokenize()作用到emotions的每个分批上并把各个返回组合，添加到列中

默认情况下，`map()`方法会对语料库（emotions）中的每个示例进行单独操作，因此设置 `batched=True` 将对推文进行分批编码。由于我们设置了 `batch_size=None`，我们的 `tokenize()` 函数将在整个数据集上作为单个批次应用。这确保了输入张量和注意力掩码在全局上具有相同的形状，我们可以看到这一操作已将新的 `input_ids` 和 `attention_mask` 列添加到数据集中：

```python
print(emotions_encoded["train"].column_names)
```

```python
['text', 'label', 'input_ids', 'attention_mask']
```

### 开始任务

```python
# TODO: 试着补全抽取隐藏层[CLS]特征的函数
def extract_hidden_states(batch):
    # Place model inputs on the GPU
    texts = tokenizer(batch['text'], padding=True,return_tensors="pt")
    inputs = {k: v.to(device) for k, v in texts.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    # Extract last hidden states
    last_hidden_state = outputs.last_hidden_state
    # Return vector for [CLS] token
    return {"hidden_state": last_hidden_state[:, 0, :].cpu().numpy()}
```

BERT 及其变体（如 DistilBERT）在预训练时，[CLS] 标记的最终隐藏状态被设计用来**聚合整个输入序列的信息**，并用于下游的分类任务。 模型在预训练过程中（例如通过 Next Sentence Prediction 任务，虽然 DistilBERT 可能没有这个任务）学习将该位置的输出调整为对整个序列有代表性的向量。

## 训练一个简单的分类器

**Scikit-Learn（sklearn）** 是 Python 里最常用的 **机器学习工具箱**，把**数据预处理、模型训练、评估、调参**封装成“搭积木”式的简单接口，让你用几行代码就能完成整套机器学习流程。

参考给的代码和Sklearn官网即可，这部分代码很容易实现。我们可以模仿HW1，统计各个模型的F1分数然后画图。

```python
# Ridge regression and classification
from sklearn import linear_model

lr_clf = linear_model.RidgeClassifier(max_iter=3000)
lr_clf.fit(X_train, y_train)
model_accuracy.append(lr_clf.score(X_valid, y_valid))
```

## 微调Transformer的调参

这部分同样容易，像HW1那样调参、绘图即可。仍然注意，调参后重新训练记得重新实例化一个model。

```python
from transformers import Trainer, TrainingArguments

#TODO: 请大家试着调整模型参数，得到分类效果更优的模型，并试着探究不同参数对模型训练效果的影响。
# 最终版
batch_size = 16
logging_steps = len(emotions_encoded["train"]) 
model_name = f"{model_ckpt}-finetuned-emotion"
training_args = TrainingArguments(output_dir=model_name,
                                  num_train_epochs=3,
                                  learning_rate=1e-4,
                     per_device_train_batch_size=batch_size,
                     per_device_eval_batch_size=batch_size,
                                  weight_decay=0.01,
                                  eval_strategy="epoch",
                                  disable_tqdm=False,
                                 logging_steps=logging_steps,
                                  push_to_hub=False, 
                                  log_level="error")
```

## 文本分析和对抗样本

这一部分仁者见仁智者见智，按照自己的理解，然后编写一些对抗样本就好。可以封装一个函数用于样本测试：

```python
def confront(custom_tweet):
    preds = classifier(custom_tweet, return_all_scores=True)
    preds_df = pd.DataFrame(preds[0])
    plt.bar(labels, 100 * preds_df["score"], color='C0')
    plt.title(f'"{custom_tweet}"')
    plt.ylabel("Class probability (%)")
    plt.show()
```

# Part 2 结语

关于Transformer还有很多有意思的机制需要我们探索，本文只是做个引子，引导完成作业需要往哪些方向学习。希望同学们可以通过自学来独立完成这个作业，而不是找人代做或者copy。

祝学业有成，前程似锦。

