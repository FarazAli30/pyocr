from PIL import Image,ImageDraw,ImageFont
from pyocr import OCR
def test_ocr():
 im=Image.new("RGB",(640,160),"white");ImageDraw.Draw(im).text((20,40),"Hello World 123",fill="black",font=ImageFont.load_default(48))
 assert "Hello" in OCR()(im).text
