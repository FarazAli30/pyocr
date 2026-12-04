import argparse
from .ocr import OCR
def main():
 a=argparse.ArgumentParser(prog="pyocr");a.add_argument("img");a.add_argument("-f","--fmt",choices=["text","json","md"],default="text");a.add_argument("-d","--draw")
 n=a.parse_args();r=OCR()(n.img)
 if n.draw:r.draw(n.draw)
 print({"text":r.text,"json":r.json(indent=1),"md":r.md()}[n.fmt])
