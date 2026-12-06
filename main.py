# ============================================================
# شبكة عصبية من الصفر (بدون PyTorch أو TensorFlow) باستخدام NumPy فقط
# الهدف: نعلّم الشبكة تتعرف على الأرقام المكتوبة بخط اليد (0 إلى 9) من داتا MNIST
# فكرة الشبكة: طبقة إدخال (784) ← طبقة مخفية (64) ← طبقة إخراج (10)
# ============================================================

import numpy as np                       # مكتبة الحسابات والمصفوفات، هي قلب المشروع كله
import os, gzip, urllib.request, struct  # os للملفات، gzip لفك الضغط، urllib للتحميل من النت، struct لقراءة البايتات
import pandas as pd                      # مستوردة لكن ما نستخدمها في هذا الملف
import matplotlib.pyplot as plt          # للرسم، مستوردة لكن ما نستخدمها في هذا الملف


# الرابط اللي بنحمّل منه داتا MNIST
BASE = "https://ossci-datasets.s3.amazonaws.com/mnist/"
# أسماء الملفات الأربعة: صور التدريب، تصنيفات التدريب، صور الاختبار، تصنيفات الاختبار
# x = الصور نفسها ، y = الرقم الصحيح لكل صورة (الإجابة)
FILES = {
    "x_train" : "train-images-idx3-ubyte.gz",
    "y_train" : "train-labels-idx1-ubyte.gz",
    "x_test" : "t10k-images-idx3-ubyte.gz",
    "y_test" : "t10k-labels-idx1-ubyte.gz"
}

# دالة التحميل: تنزّل الملف مرة وحدة بس، ولو موجود من قبل ما تعيد تحميله
def download(NAME, Folder="mnist"):
    """ This frunction will download the dataset from the internet into folder Called mnist """
    os.makedirs(Folder, exist_ok=True)               # تسوي مجلد mnist لو مو موجود
    path = os.path.join(Folder, NAME)                # مسار الملف داخل المجلد
    if not os.path.exists(path):                     # لو الملف مو موجود...
        urllib.request.urlretrieve(BASE + NAME, path)  # ...نحمّله من النت
    return path                                      # نرجّع مسار الملف

# دالة قراءة ملفات IDX (هذا الفورمات اللي محفوظة فيه MNIST)
# كل ملف يبدأ بـ "هيدر" فيه معلومات عن شكل البيانات، وبعده البيانات نفسها
def load_idx(path):
    """ This function to load the idx files, and read the header for every file to know the info for it """
    with gzip.open(path, "rb") as f: # Open the files and unzip the gz file
        # أول 4 بايت اسمها magic number، نقرأها كرقم صحيح (big-endian = البايت الكبير أول)
        magic, = struct.unpack(">I", f.read(4)) # big-endian 4-byte int
        # آخر بايت من الـ magic يقول لنا كم بُعد للبيانات (الصور 3 أبعاد، التصنيفات بُعد واحد)
        ndim = magic & 0xFF                      # last byte = number of dimensions
        # نقرأ حجم كل بُعد، مثلاً للصور: (60000, 28, 28)
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        # باقي الملف كله هو البيانات، كل بكسل = بايت واحد من 0 إلى 255
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(shape)   # نرتّب البيانات بالشكل الصحيح ونرجعها


# نحمّل الملفات الأربعة ونقراها
x_train = load_idx(download(FILES["x_train"]))   # 60000 صورة تدريب، كل صورة 28×28
x_test = load_idx(download(FILES["x_test"]))     # 10000 صورة اختبار
y_train = load_idx(download(FILES["y_train"]))   # الرقم الصحيح لكل صورة تدريب
y_test = load_idx(download(FILES["y_test"]))     # الرقم الصحيح لكل صورة اختبار


# Now we are going to flatten and scale the Dataset
# Before that the data where as this shape (60000, 28, 28) now with the reshape it like (6000, 784)
# And for the .astype() the data is uint8 which mean the color from 0 - 255 and this will distroy the data we need to make the data between 0 - 1
# So we turn it into float32. why not float64 because the 32 is less memory taker and more prestion
# بالعربي: نفرد كل صورة 28×28 إلى سطر واحد فيه 784 رقم (لأن الشبكة تاخذ مدخلات على شكل سطر)
# ونقسم على 255 عشان تصير قيم البكسلات بين 0 و 1، وهذا يخلي التدريب أسهل وأثبت
X_train = x_train.reshape(60000, 784).astype(np.float32) / 255.0
X_test = x_test.reshape(10000, 784).astype(np.float32) / 255.0



# One-hot encoding: نحوّل الرقم إلى سطر فيه 10 خانات، كلها صفر إلا خانة الرقم الصحيح = 1
# مثال: الرقم 3 يصير [0,0,0,1,0,0,0,0,0,0]
# ليش؟ لأن الشبكة تطلع 10 احتمالات (وحدة لكل رقم)، فلازم الإجابة الصحيحة تكون بنفس الشكل عشان نقارن
def one_hot(y, num_clases=10):
    """ This function we take the dataset that we want to predict and return matrix with 10 zeros and 1 one to tell the neurons this right or wrong """
    out = np.zeros((len(y), num_clases), dtype=np.float32)   # مصفوفة أصفار: عدد الصفوف = عدد الصور، والأعمدة = 10
    for i in range(len(y)):          # نمر على كل صورة
        label = y[i]                 # الرقم الصحيح لهذي الصورة
        out[i, label] = 1.0          # نحط 1 في خانة الرقم الصحيح
    return out


# نطبق الـ one-hot على تصنيفات التدريب والاختبار
Y_one_hot_train = one_hot(y_train)
Y_one_hot_test = one_hot(y_test)


# ======================= دوال رياضية =======================

# Sigmoid: دالة تفعيل تاخذ أي رقم وترجعه بين 0 و 1
# نستخدمها في الطبقة المخفية عشان نضيف "لا خطية" للشبكة، بدونها الشبكة تصير مجرد معادلة خطية
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# مشتقة الـ sigmoid، نحتاجها في الـ backpropagation
# انتبهوا: هنا z المفروض تكون ناتج الـ sigmoid نفسه (يعني a1) مو الرقم قبل التفعيل
# لأن مشتقة sigmoid = sigmoid × (1 - sigmoid)
def sigmoid_derivative(z):
    return z * (1 - z)

# Softmax: تحوّل مخرجات الطبقة الأخيرة (10 أرقام) إلى احتمالات مجموعها = 1
# مثلاً: الشبكة متأكدة 90% إنه 7، و 5% إنه 1 ... إلخ
# طرح أكبر قيمة (np.max) حركة عشان الأرقام ما تكبر مرة وتسبب overflow، وما تغيّر النتيجة
def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# Cross-Entropy Loss: تقيس قد إيش الشبكة غلطانة (كل ما قلّ الرقم كان أحسن)
# تعاقب الشبكة بقوة لو كانت واثقة من إجابة غلط
# الـ 1e-9 رقم صغير جداً عشان ما ناخذ log(0) اللي يطلع ما لا نهاية
def cross_entropy_loss(y_true, y_pred):
    return -np.mean(np.sum(y_true * np.log(y_pred + 1e-9), axis=1))

# الدقة: نسبة الصور اللي الشبكة توقعتها صح
# argmax ترجع رقم الخانة اللي فيها أعلى قيمة = الرقم اللي اختارته الشبكة
def accuracy(y_true, y_pred):
    return np.mean(np.argmax(y_true, axis=1) == np.argmax(y_pred, axis=1))


# ======================= الشبكة العصبية =======================

class NeuralNetwork:
    # التهيئة: نجهز الأوزان (W) والانحيازات (b) لكل طبقة
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        # W1: أوزان بين طبقة الإدخال (784) والطبقة المخفية (64)
        # نبدأها بأرقام عشوائية صغيرة (× 0.01)، لو كلها صفر كل النيورونات بتتعلم نفس الشي
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))              # bias الطبقة المخفية، نبدأه أصفار
        # W2: أوزان بين الطبقة المخفية (64) وطبقة الإخراج (10)
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))              # bias طبقة الإخراج
        # معدل التعلم: قد إيش نعدّل الأوزان كل خطوة (كبير = سريع بس ممكن يخرب، صغير = بطيء)
        self.learning_rate = learning_rate

    # Forward Pass: نمرر الصورة من أول الشبكة لآخرها ونطلع التوقع
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1      # ضرب المدخلات في الأوزان + bias (الطبقة المخفية قبل التفعيل)
        self.a1 = sigmoid(self.z1)                  # نطبق sigmoid ← مخرجات الطبقة المخفية
        self.z2 = np.dot(self.a1, self.W2) + self.b2  # نفس الشي للطبقة الأخيرة
        self.a2 = softmax(self.z2)                  # نحولها لاحتمالات للأرقام 0-9
        return self.a2                              # نحفظ القيم في self لأن الـ backward يحتاجها

    # Backward Pass (Backpropagation): نحسب قد إيش كل وزن ساهم في الغلط، ونعدله
    # نمشي من آخر الشبكة لأولها (عشان كذا اسمها backward)
    def backward(self, X, y_true, y_pred):
        m = X.shape[0]          # عدد الصور في الدفعة، نقسم عليه عشان ناخذ المتوسط

        # --- الطبقة الأخيرة ---
        # لما نستخدم softmax مع cross-entropy، المشتقة تطلع بسيطة جداً: التوقع - الصح
        dz2 = y_pred - y_true
        dw2 = np.dot(self.a1.T , dz2) / m                   # تدرج أوزان W2
        db2 = np.sum(dz2, axis=0, keepdims=True) / m        # تدرج bias b2

        # --- الطبقة المخفية ---
        # نرجّع الغلط للطبقة المخفية عن طريق W2، ونضربه في مشتقة sigmoid (Chain Rule)
        dz1 = np.dot(dz2, self.W2.T) * sigmoid_derivative(self.a1)
        dw1 = np.dot(X.T, dz1) / m                          # تدرج أوزان W1
        db1 = np.sum(dz1, axis=0, keepdims=True) / m        # تدرج bias b1

        # --- تحديث الأوزان (Gradient Descent) ---
        # نمشي عكس اتجاه التدرج عشان نقلل الغلط: الوزن الجديد = القديم - معدل التعلم × التدرج
        self.W1 -= self.learning_rate * dw1
        self.b1 -= self.learning_rate * db1
        self.W2 -= self.learning_rate * dw2
        self.b2 -= self.learning_rate * db2

    # التدريب: نكرر forward + backward على الداتا كلها عدة مرات
    # epoch = مرة وحدة نمر فيها على كل صور التدريب
    # batch_size = كم صورة نمررها مع بعض قبل ما نحدّث الأوزان (Mini-batch Gradient Descent)
    def train(self, X, y, epochs=10, batch_size=64):
        m = X.shape[0]                        # عدد صور التدريب (60000)
        for epoch in range(epochs):
            idx = np.random.permutation(m)    # نخلط ترتيب الصور كل epoch عشان الشبكة ما تحفظ الترتيب
            for i in range(0, m, batch_size): # نقسم الصور لدفعات كل وحدة 64 صورة
                batch = idx[i:i + batch_size] # أرقام الصور في هذي الدفعة
                xb, yb = X[batch], y[batch]   # الصور والإجابات الصحيحة للدفعة

                y_pred = self.forward(xb)                 # 1) نتوقع
                self.backward(xb, yb, y_pred=y_pred)      # 2) نحسب الغلط ونعدل الأوزان

            # بعد كل epoch نحسب الخسارة على كل داتا التدريب عشان نشوف هل الشبكة تتحسن
            loss = cross_entropy_loss(y, self.forward(X))
            print(f"Epoch {epoch}, Loss: {loss:.2f}")

    # التوقع: نمرر الصور ونرجع الرقم اللي له أعلى احتمال لكل صورة
    def predict(self, X):
        y_pred = self.forward(X)
        return np.argmax(y_pred, axis=1)


# ======================= الإعدادات والتشغيل =======================

input_size = 784      # عدد المدخلات = عدد البكسلات في الصورة (28 × 28)
hidden_size = 64      # عدد النيورونات في الطبقة المخفية
output_size = 10      # عدد المخرجات = الأرقام من 0 إلى 9
learning_rate = 0.1   # معدل التعلم


# نسوي الشبكة وندربها
nn = NeuralNetwork(input_size, hidden_size, output_size, learning_rate)
nn.train(X_train, Y_one_hot_train, epochs=1000)   # ملاحظة: 1000 epoch كثير ويطول وقت التدريب

# نختبر الشبكة على صور ما شافتها أبداً وقت التدريب (هذا الاختبار الحقيقي)
y_test_pred = nn.predict(X_test)
# نحول التوقعات لـ one-hot عشان نقدر نقارنها بنفس دالة accuracy
test_accuracy = accuracy(Y_one_hot_test, one_hot(y_test_pred))
# ملاحظة: الدقة هنا رقم بين 0 و 1 (مثلاً 0.97)، فلو تبونها نسبة مئوية لازم تنضرب في 100 مو 1
print(f"Test Accuracy: {test_accuracy * 1:.2f}%")

# نحفظ الأوزان في ملف عشان نستخدمها بعدين في predction.py بدون ما نعيد التدريب
np.savez("mnist_weights.npz", W1=nn.W1, b1=nn.b1, W2=nn.W2, b2=nn.b2)