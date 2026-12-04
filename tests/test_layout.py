from pyocr.layout import Word,lines,tables
W=lambda t,x,y:Word(t,(x,y,x+50,y+10))
def test_tbl():
 L=lines([W("a",0,0),W("b",200,0),W("c",0,30),W("d",200,30),W("e",0,90)])
 assert len(L)==3 and tables(L)[0]==[[["a","b"],["c","d"]]]
