LATEXMK ?= latexmk
DECK := search-o1-critical

.PHONY: all clean

all:
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 $(DECK).tex

clean:
	$(LATEXMK) -c $(DECK).tex
	$(RM) $(DECK).nav $(DECK).snm $(DECK).synctex.gz
