# Builds a reference corpus for draco_ref and draco_fuzz:
#   python3 make_corpus.py <out folder>
#
# Downloads the glTF-Draco variants of the Khronos sample models, writes each
# primitive's Draco stream as a .drc, re-encodes a few of them at every
# compression level so every traversal and prediction scheme shows up, then
# decodes everything with the reference draco_decoder into .ply files beside
# them. Needs draco_encoder and draco_decoder on PATH; neither is linked into
# anything, they only produce test data.

import json, os, subprocess, sys, urllib.parse, urllib.request

BASE    = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/'
REENCODE = ['Duck', 'BoomBox', 'Corset', 'Lantern', 'Avocado', 'BrainStem', 'CesiumMilkTruck']

def fetch(url, path):
    if os.path.exists(path): return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)

def main(out):
    models = os.path.join(out, 'models')
    os.makedirs(models, exist_ok=True)
    index_path = os.path.join(models, 'model-index.json')
    fetch(BASE + 'model-index.json', index_path)

    streams = []
    for model in json.load(open(index_path)):
        gltf_name = model.get('variants', {}).get('glTF-Draco')
        if not gltf_name: continue
        name = model['name']
        url  = BASE + name + '/glTF-Draco/'
        dir_ = os.path.join(models, name)
        fetch(url + urllib.parse.quote(gltf_name), os.path.join(dir_, gltf_name))
        gltf = json.load(open(os.path.join(dir_, gltf_name)))
        for buffer in gltf['buffers']:
            fetch(url + urllib.parse.quote(buffer['uri']), os.path.join(dir_, urllib.parse.unquote(buffer['uri'])))
        buffers = [open(os.path.join(dir_, urllib.parse.unquote(b['uri'])), 'rb').read() for b in gltf['buffers']]

        for m, mesh in enumerate(gltf['meshes']):
            for p, prim in enumerate(mesh['primitives']):
                ext = prim.get('extensions', {}).get('KHR_draco_mesh_compression')
                if not ext: continue
                view  = gltf['bufferViews'][ext['bufferView']]
                start = view.get('byteOffset', 0)
                path  = os.path.join(out, f'{name}_{m}_{p}.drc')
                open(path, 'wb').write(buffers[view['buffer']][start:start + view['byteLength']])
                streams.append(path)
        print(name)

    # The reference decoder's OBJ output makes a clean encoder input
    for name in REENCODE:
        src = os.path.join(out, f'{name}_0_0.drc')
        if not os.path.exists(src): continue
        obj = os.path.join(models, f'{name}.obj')
        subprocess.run(['draco_decoder', '-i', src, '-o', obj], check=True, capture_output=True)
        variants = [[f'cl{cl}', '-cl', str(cl)] for cl in range(11)]
        variants += [['q16', '-qp', '16', '-qt', '14', '-qn', '12', '-cl', '10'],
                     ['q4',  '-qp', '4',  '-qt', '4',  '-qn', '4',  '-cl', '6'],
                     ['qp0', '-qp', '0',  '-qt', '0',  '-qn', '0']]
        for tag, *args in variants:
            path = os.path.join(out, f'{name}_{tag}.drc')
            subprocess.run(['draco_encoder', '-i', obj, '-o', path] + args, check=True, capture_output=True)
            streams.append(path)

    for path in streams:
        subprocess.run(['draco_decoder', '-i', path, '-o', path[:-4] + '.ply'], check=True, capture_output=True)
    print(f'{len(streams)} streams in {out}')

if __name__ == '__main__':
    if len(sys.argv) != 2: sys.exit('usage: make_corpus.py <out folder>')
    main(sys.argv[1])
