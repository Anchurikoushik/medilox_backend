# The MediLogix multi-agent team

Paste into https://mermaid.live

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	supervisor(supervisor)
	data(data)
	policy(policy)
	drafting(drafting)
	__end__([<p>__end__</p>]):::last
	__start__ --> supervisor;
	data --> supervisor;
	drafting --> supervisor;
	policy --> supervisor;
	supervisor -.-> __end__;
	supervisor -.-> data;
	supervisor -.-> drafting;
	supervisor -.-> policy;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
