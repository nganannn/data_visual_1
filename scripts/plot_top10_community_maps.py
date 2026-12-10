"""Readable top-ten induced networks from the final Louvain model."""
from pathlib import Path
import pickle
import math
import textwrap
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/rq3/community_maps/top10'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'outputs/rq2_temporal/models_for_rq3.pkl').open('rb') as f:
        model = pickle.load(f)
    graph = model['graph']
    colors = ['#007F9C','#D77923','#8255A5','#29966B']
    rows = []
    for i, group in enumerate(model['partitions']['Louvain'], 1):
        if len(group) < 10:
            continue
        full = graph.subgraph(group)
        strength = dict(full.degree(weight='weight'))
        top = sorted(full, key=lambda n: (-strength[n],str(n)))[:10]
        sub = full.subgraph(top)
        # Circular arrangement keeps every product label outside the network.
        pos = {n:(math.cos(math.pi/2-2*math.pi*j/10),math.sin(math.pi/2-2*math.pi*j/10)) for j,n in enumerate(top)}
        # Highlight the strongest actual links as a readable backbone. All actual
        # links between these ten products are retained in the accompanying matrix.
        edges = sorted(sub.edges(data=True),key=lambda e:(-e[2]['weight'],str(e[0]),str(e[1])))
        keep = {(min(a,b),max(a,b)) for a,b in nx.maximum_spanning_tree(sub,weight='weight').edges()}
        keep.update((min(a,b),max(a,b)) for a,b,d in edges[:10])
        chosen = [(a,b,d) for a,b,d in edges if (min(a,b),max(a,b)) in keep]
        fig,ax = plt.subplots(figsize=(15,14),facecolor='white')
        nx.draw_networkx_edges(sub,pos,ax=ax,edgelist=[(a,b) for a,b,d in chosen],
            width=[1+4*d['weight']/edges[0][2]['weight'] for a,b,d in chosen],alpha=.55,edge_color=colors[i-1])
        nx.draw_networkx_nodes(sub,pos,ax=ax,nodelist=top,node_color=colors[i-1],
            node_size=[500+1000*strength[n]/strength[top[0]] for n in top],edgecolors='white',linewidths=2)
        nx.draw_networkx_labels(sub,pos,ax=ax,labels={n:str(j+1) for j,n in enumerate(top)},font_color='white',font_weight='bold',font_size=12)
        nx.draw_networkx_edge_labels(sub,pos,ax=ax,edge_labels={(a,b):f"{int(d['weight']):,}" for a,b,d in chosen},font_size=9,rotate=False,bbox=dict(facecolor='white',edgecolor='none',alpha=.95,pad=2))
        for n in top:
            x,y=pos[n]
            ax.text(x*1.24,y*1.24,textwrap.fill(str(model['lookup'][n]),24),ha='center',va='center',fontsize=11,fontweight='bold',color='#223348')
        ax.set_xlim(-1.7,1.7);ax.set_ylim(-1.55,1.55);ax.axis('off')
        ax.set_title(f'COMMUNITY {i} | TOP 10 PRODUCT TYPES',fontsize=21,weight='bold',pad=25)
        fig.savefig(OUT/f'community_{i:02d}_top10.png',dpi=200,bbox_inches='tight')
        plt.close(fig)
        for a,b,d in edges:
            rows.append([i,model['lookup'][a],model['lookup'][b],int(d['weight']),(min(a,b),max(a,b)) in keep])
        print(f'Group {i}: 10 nodes, {len(edges)} actual links, {len(chosen)} displayed links')
    with (OUT/'top10_relationships.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['Community','ProductA','ProductB','SharedInvoices','DisplayedOnMap']);w.writerows(rows)

if __name__ == '__main__':
    main()
