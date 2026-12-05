import numpy as np
from PIL import Image

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)

w = np.load("mnist_weights.npz")
W1, b1, W2, b2 = w["W1"], w["b1"], w["W2"], w["b2"]

def predict(x):
    a1 = sigmoid(x @ W1 + b1)
    return softmax(a1 @ W2 + b2)

def preprocess(path):
    img = np.array(Image.open(path).convert("L"), dtype=np.float32)  # تدرج رمادي

    # MNIST: رقم أبيض على خلفية سوداء. لو صورتك خلفيتها فاتحة نعكسها
    if img.mean() > 127:
        img = 255 - img

    # نقص حدود الرقم عشان ما تضيع مساحة على الفراغ
    ys, xs = np.where(img > 50)
    img = img[ys.min():ys.max()+1, xs.min():xs.max()+1]

    # مثل MNIST: الرقم داخل مربع 20x20 في نص صورة 28x28
    h, w_ = img.shape
    s = 20 / max(h, w_)
    pil = Image.fromarray(img.astype(np.uint8)).resize(
        (max(1, int(w_*s)), max(1, int(h*s))), Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(pil, ((28 - pil.width)//2, (28 - pil.height)//2))

    return (np.array(canvas, dtype=np.float32) / 255.0).reshape(1, 784)

x = preprocess("/Users/zeyadalofie/codes/Ai-codes/Neural_Network_From_Scratch/Neural_Network_From_scratch/‏لقطة الشاشة ١٤٤٨-٠٦-٢٥ في ٨.٠٤.٠٢ ص.png")
probs = predict(x)[0]
print("التوقع:", probs.argmax(), f"(الثقة {probs.max()*100:.1f}%)")