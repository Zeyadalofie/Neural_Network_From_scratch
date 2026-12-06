# ============================================================
# هذا الملف يستخدم الأوزان اللي تدربت في main.py عشان يتوقع رقم من صورة حقيقية
# يعني: تعطيه صورة رقم مكتوب بيدك ← يقولك وش الرقم ونسبة ثقته
# ============================================================

import numpy as np
from PIL import Image    # مكتبة Pillow لفتح الصور والتعديل عليها

# نفس دالة sigmoid اللي في main.py (نعيد كتابتها هنا لأن الملف مستقل)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# نفس دالة softmax اللي في main.py، تحول المخرجات لاحتمالات
def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

# نحمّل الأوزان المحفوظة من التدريب (ما نحتاج ندرب من جديد)
w = np.load("mnist_weights.npz")
W1, b1, W2, b2 = w["W1"], w["b1"], w["W2"], w["b2"]

# التوقع = نفس الـ forward pass في main.py بالضبط
# @ هي ضرب مصفوفات (نفس np.dot)
def predict(x):
    a1 = sigmoid(x @ W1 + b1)          # الطبقة المخفية
    return softmax(a1 @ W2 + b2)       # طبقة الإخراج ← 10 احتمالات

# تجهيز الصورة: لازم نخلي صورتنا تشبه صور MNIST قدر الإمكان، وإلا الشبكة بتتلخبط
# لأن الشبكة ما شافت إلا صور بهذا الشكل وقت التدريب
def preprocess(path):
    img = np.array(Image.open(path).convert("L"), dtype=np.float32)  # تدرج رمادي

    # MNIST: رقم أبيض على خلفية سوداء. لو صورتك خلفيتها فاتحة نعكسها
    # (لو متوسط البكسلات فوق 127 معناها الصورة فاتحة غالباً)
    if img.mean() > 127:
        img = 255 - img

    # نقص حدود الرقم عشان ما تضيع مساحة على الفراغ
    # نلقى أماكن البكسلات اللي فيها كتابة (أفتح من 50) ونقص من أول بكسل لآخر بكسل
    ys, xs = np.where(img > 50)
    img = img[ys.min():ys.max()+1, xs.min():xs.max()+1]

    # مثل MNIST: الرقم داخل مربع 20x20 في نص صورة 28x28
    h, w_ = img.shape                  # طول وعرض الرقم بعد القص
    s = 20 / max(h, w_)                # نسبة التصغير عشان أطول ضلع يصير 20 بكسل (ونحافظ على النسبة)
    # نغير حجم الرقم (LANCZOS طريقة تصغير تحافظ على جودة الصورة)
    pil = Image.fromarray(img.astype(np.uint8)).resize(
        (max(1, int(w_*s)), max(1, int(h*s))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)    # صورة سوداء فاضية 28×28
    # نلصق الرقم في نص الصورة السوداء
    canvas.paste(pil, ((28 - pil.width)//2, (28 - pil.height)//2))

    # نقسم على 255 (نفس التدريب) ونفرد الصورة لسطر واحد فيه 784 رقم
    return (np.array(canvas, dtype=np.float32) / 255.0).reshape(1, 784)

# مسار الصورة اللي نبي نجربها (غيّروه لمسار صورتكم)
x = preprocess("/Users/zeyadalofie/codes/Ai-codes/Neural_Network_From_Scratch/Neural_Network_From_scratch/‏لقطة الشاشة ١٤٤٨-٠٦-٢٥ في ٨.٠٤.٠٢ ص.png")
probs = predict(x)[0]      # [0] لأن عندنا صورة وحدة بس، فناخذ أول صف
# argmax = الرقم اللي له أعلى احتمال ، max = نسبة الثقة فيه
print("التوقع:", probs.argmax(), f"(الثقة {probs.max()*100:.1f}%)")