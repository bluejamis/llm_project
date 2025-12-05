# search_langgraph
Do search on Google


## tree
.

├── .env			            # 환경 변수  
├── requirements.txt  
├── main.py                     # Agent 실행  
├── core/  
│   └── agent_graph.py  
│   └── prompts.py  
└── tools/  
    ├── calculator.py  
    └── clock.py  

##

(Linux)  
- sudo apt update
- sudo apt install graphviz libgraphviz-dev

(macOS)  
- brew install graphviz

(Conda)  
- conda install -c conda-forge pygraphviz


pip install -r requirements.txt