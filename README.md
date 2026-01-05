# search_langgraph
Do search on Google


## tree
.  
├── .env			            # 환경 변수  
├── requirements.txt  
├── main.py                     # Agent 실행 (Terminal)  
├── main_ui.py                  # Agent 실행 (Gradio UI)  
├── core/  
│   ├── agent_graph.py  
│   ├── prompts.py  
│   ├── rag_client.py  
│   └── ui.py  
├── tools/  
│   ├── calculator.py  
│   ├── clock.py  
│   ├── google_search.py  
│   ├── memory.py  
│   └── rag_mcp.py  
└── data/  
    ├── docs  
    ├── memory  
    └── rag_index  

##
If you want to use conda:  

- conda create -n search_langgraph python==3.12.0

##
If you want visualizations of a graph:  

(Conda)  

- conda install -c conda-forge graphviz
- conda install -c conda-forge pygraphviz

(Linux)  
- sudo apt update
- sudo apt install graphviz libgraphviz-dev
  
  
(on main.py)  
- DRAW_GRAPH_ENABLED = True

##

- pip install -r requirements.txt  

##

- python main.py

- python main_ui.py