### RTX PRO 6000 (188 SMs)

| comparison | mode | c=1 | c=4 (bgen4) | c=8 (bgen8) | total | rows diverged | first-divergence rate |
|---|---|---|---|---|---|---|---|
| G1 gate: head vs d3ddafb4+d72817f5 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |

| arm/mode | tokens/window c=1 | c=4 | c=8 |
|---|---|---|---|
| H spec8 | 1.9692 | 2.5859 | 1.6954 |
| H df2rel | 1.9692 | 2.5859 | 1.6954 |
| H df2nvfp4 | 1.9692 | 2.5859 | 1.6954 |
| H default | 1.9692 | 2.5859 | 1.6954 |
| C spec8 | 1.9692 | 2.6392 | 2.3814 |
| C df2rel | 1.9692 | 2.6392 | 2.3814 |
| C df2nvfp4 | 1.9692 | 2.6392 | 2.3814 |
| C default | 1.9692 | 2.6392 | 2.3814 |
| P spec8 | 1.9692 | 2.6392 | 2.3814 |
| P df2rel | 1.9692 | 2.6392 | 2.3814 |
| P df2nvfp4 | 1.9692 | 2.6392 | 2.3814 |
| P default | 1.9692 | 2.6392 | 2.3814 |

auto-DF2 default line: {'H_spec0': False, 'H_spec8': True, 'H_df2rel': False, 'H_df2nvfp4': False, 'H_default': True} 

### RTX 5090 (170 SMs)

| comparison | mode | c=1 | c=4 (bgen4) | c=8 (bgen8) | total | rows diverged | first-divergence rate |
|---|---|---|---|---|---|---|---|
| G1 gate: head vs d3ddafb4+d72817f5 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G1 gate: head vs d3ddafb4+d72817f5 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| G2 gate: head mode vs head --spec 0 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: head vs plain d3ddafb4 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | spec0 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: control vs plain d3ddafb4 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | spec8 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | df2rel | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | df2nvfp4 | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |
| info: d3ddafb4 mode vs its --spec 0 | default | 128/128 | 256/256 | 512/512 | 896/896 | 0/14 | 0.0 |

| arm/mode | tokens/window c=1 | c=4 | c=8 |
|---|---|---|---|
| H spec8 | 1.8551 | 2.1333 | 1.6151 |
| H df2rel | 1.8551 | 2.1333 | 1.6151 |
| H df2nvfp4 | 1.8551 | 2.1333 | 1.6151 |
| H default | 1.8551 | 2.1333 | 1.6151 |
| C spec8 | 1.8551 | 2.1333 | 2.107 |
| C df2rel | 1.8551 | 2.1333 | 2.107 |
| C df2nvfp4 | 1.8551 | 2.1333 | 2.107 |
| C default | 1.8551 | 2.1333 | 2.107 |
| P spec8 | 1.8551 | 2.1333 | 2.107 |
| P df2rel | 1.8551 | 2.1333 | 2.107 |
| P df2nvfp4 | 1.8551 | 2.1333 | 2.107 |
| P default | 1.8551 | 2.1333 | 2.107 |

auto-DF2 default line: {'H_spec0': False, 'H_spec8': True, 'H_df2rel': False, 'H_df2nvfp4': False, 'H_default': True} 

