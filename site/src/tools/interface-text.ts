// The words inside a running tool, for the pages in other languages
// (locales.ts). The tools themselves speak English; on /es/, /pt/, /de/ and
// /ja/ this replaces each text as it appears, before it is painted. A text
// that is missing here stays English. File names are never touched: they are
// marked translate="no".
import type { LocaleCode } from './locales';

const LANGUAGES: LocaleCode[] = ['es', 'pt', 'de', 'ja'];
type Words = [es: string, pt: string, de: string, ja: string];

const TEXT: Record<string, Words> = {
  Model: ['Modelo', 'Modelo', 'Modell', 'モデル'],
  Tool: ['Segundo modelo', 'Segundo modelo', 'Zweites Modell', '2つ目のモデル'],
  Sample: ['Ejemplo', 'Exemplo', 'Beispiel', 'サンプル'],
  'Loading…': ['Cargando…', 'Carregando…', 'Lädt…', '読み込み中…'],
  'Open a file': ['Abrir archivo', 'Abrir arquivo', 'Datei öffnen', 'ファイルを開く'],
  Open: ['Abrir', 'Abrir', 'Öffnen', '開く'],
  Shading: ['Sombreado', 'Sombreamento', 'Darstellung', '表示'],
  Solid: ['Sólido', 'Sólido', 'Fläche', 'ソリッド'],
  Triangles: ['Triángulos', 'Triângulos', 'Dreiecke', '三角形'],
  'Solid with its triangles': ['Sólido con sus triángulos', 'Sólido com seus triângulos', 'Fläche mit Dreiecken', 'ソリッドと三角形'],
  'See through': ['Transparente', 'Transparente', 'Durchsichtig', '透過'],
  Before: ['Antes', 'Antes', 'Vorher', '変更前'],
  'Shows the model as it was. Click again for the result.': ['Muestra el modelo como estaba. Pulsa otra vez para ver el resultado.', 'Mostra o modelo como era. Clique de novo para ver o resultado.', 'Zeigt das Modell, wie es war. Noch ein Klick zeigt das Ergebnis.', '元のモデルを表示します。もう一度押すと結果に戻ります。'],
  'Fit to view': ['Ajustar a la vista', 'Ajustar à vista', 'Einpassen', '全体を表示'],
  'The width of a grid square. Files hold no unit, so millimetres are assumed.': ['El ancho de un cuadro de la cuadrícula. Los archivos no guardan la unidad, así que se suponen milímetros.', 'A largura de um quadrado da grade. Os arquivos não guardam a unidade, por isso são considerados milímetros.', 'Die Breite eines Kästchens. Dateien enthalten keine Einheit, deshalb werden Millimeter angenommen.', 'グリッド1マスの幅です。ファイルには単位がないため、ミリメートルとして扱います。'],
  Move: ['Mover', 'Mover', 'Verschieben', '移動'],
  Rotate: ['Girar', 'Girar', 'Drehen', '回転'],
  Scale: ['Escalar', 'Escalar', 'Skalieren', '拡大縮小'],
  'Move the tool': ['Mover el segundo modelo', 'Mover o segundo modelo', 'Zweites Modell verschieben', '2つ目のモデルを移動'],
  'Rotate the tool': ['Girar el segundo modelo', 'Girar o segundo modelo', 'Zweites Modell drehen', '2つ目のモデルを回転'],
  'Scale the tool': ['Escalar el segundo modelo', 'Escalar o segundo modelo', 'Zweites Modell skalieren', '2つ目のモデルを拡大縮小'],
  Sphere: ['Esfera', 'Esfera', 'Kugel', '球'],
  Cube: ['Cubo', 'Cubo', 'Würfel', '立方体'],
  Cylinder: ['Cilindro', 'Cilindro', 'Zylinder', '円柱'],
  Cone: ['Cono', 'Cone', 'Kegel', '円錐'],
  Torus: ['Toro', 'Toro', 'Torus', 'トーラス'],
  'Working…': ['Calculando…', 'Calculando…', 'Rechnet…', '計算中…'],
  Stop: ['Detener', 'Parar', 'Stopp', '停止'],
  'Stopped. Change a setting to start again.': ['Detenido. Cambia un ajuste para empezar de nuevo.', 'Parado. Mude um ajuste para começar de novo.', 'Gestoppt. Ändere eine Einstellung, um neu zu starten.', '停止しました。設定を変えるとやり直します。'],
  'Make it watertight': ['Cerrarlo', 'Fechar o modelo', 'Wasserdicht machen', '穴をふさぐ'],
  'This model has open edges, and this tool needs a watertight one.': ['Este modelo tiene aristas abiertas y la herramienta necesita uno estanco.', 'Este modelo tem arestas abertas e a ferramenta precisa de um modelo estanque.', 'Dieses Modell hat offene Kanten, das Werkzeug braucht ein wasserdichtes.', 'このモデルには開いた辺があります。このツールには水密なモデルが必要です。'],
  'Time Crater took on this device, in WebAssembly on one CPU thread.': ['Tiempo que tardó Crater en este dispositivo, en WebAssembly con un hilo de CPU.', 'Tempo que o Crater levou neste dispositivo, em WebAssembly com uma thread de CPU.', 'So lange brauchte Crater auf diesem Gerät, in WebAssembly mit einem CPU-Thread.', 'この端末での処理時間（WebAssembly、CPU 1スレッド）です。'],
  'File format': ['Formato de archivo', 'Formato do arquivo', 'Dateiformat', 'ファイル形式'],
  '3D printing. Triangles only.': ['Impresión 3D. Solo triángulos.', 'Impressão 3D. Só triângulos.', '3D-Druck. Nur Dreiecke.', '3Dプリント向け。三角形のみ。'],
  'Slicers: Bambu Studio, Orca, Prusa, Cura. Keeps objects and millimetres.': ['Laminadores: Bambu Studio, Orca, Prusa, Cura. Conserva los objetos y los milímetros.', 'Fatiadores: Bambu Studio, Orca, Prusa, Cura. Mantém os objetos e os milímetros.', 'Slicer: Bambu Studio, Orca, Prusa, Cura. Behält Objekte und Millimeter.', 'スライサー向け（Bambu Studio、Orca、Prusa、Cura）。オブジェクトとミリ単位を保持します。'],
  'Most 3D programs.': ['La mayoría de los programas 3D.', 'A maioria dos programas 3D.', 'Die meisten 3D-Programme.', 'ほとんどの3Dソフトに対応。'],
  'Scans and research. Compact and connected.': ['Escaneos e investigación. Compacto y conectado.', 'Escaneamentos e pesquisa. Compacto e conectado.', 'Scans und Forschung. Kompakt und verbunden.', 'スキャンや研究向け。コンパクトで、頂点がつながっています。'],
  'Web, games and AR, in one compact file.': ['Web, juegos y RA, en un archivo compacto.', 'Web, jogos e RA, em um arquivo compacto.', 'Web, Spiele und AR, in einer kompakten Datei.', 'ウェブ、ゲーム、AR 向けの1つのコンパクトなファイル。'],
  'The same as GLB, as readable text.': ['Lo mismo que GLB, como texto legible.', 'O mesmo que GLB, como texto legível.', 'Dasselbe wie GLB, als lesbarer Text.', 'GLB と同じ内容を、読めるテキストで保存。'],
  'Opens in AR on iPhone and iPad.': ['Se abre en RA en iPhone y iPad.', 'Abre em RA no iPhone e no iPad.', 'Öffnet sich in AR auf iPhone und iPad.', 'iPhone と iPad の AR で開けます。'],
  Save: ['Guardar', 'Salvar', 'Speichern', '保存'],
  'Continue in the editor': ['Seguir en el editor (en inglés)', 'Continuar no editor (em inglês)', 'Im Editor weiterarbeiten (Englisch)', 'エディタで続ける（英語）'],
  'Free and open source.': ['Gratis y de código abierto.', 'Grátis e de código aberto.', 'Kostenlos und quelloffen.', '無料のオープンソースです。'],
  'Star Crater on GitHub': ['Dale una estrella a Crater en GitHub', 'Dê uma estrela ao Crater no GitHub', 'Gib Crater einen Stern auf GitHub', 'GitHub で Crater にスターを付ける'],
  'to help others find it.': ['para que más gente lo encuentre.', 'para que mais gente o encontre.', 'damit andere es finden.', 'と、他の人にも見つけてもらいやすくなります。'],
  Options: ['Ajustes', 'Ajustes', 'Einstellungen', '設定'],
  'What is this?': ['¿Qué es esto?', 'O que é isso?', 'Was ist das?', 'これは何？'],
  Unit: ['Unidad', 'Unidade', 'Einheit', '単位'],
  Keep: ['Igual', 'Manter', 'Behalten', 'そのまま'],
  'Slicers read millimetres. GLB, glTF, FBX, DAE and Blender files usually count in metres, so a part from there opens a thousand times too small.': ['Los laminadores leen milímetros. Los archivos GLB, glTF, FBX, DAE y de Blender suelen medir en metros, así que esas piezas se abren mil veces más pequeñas.', 'Os fatiadores leem milímetros. Arquivos GLB, glTF, FBX, DAE e do Blender costumam medir em metros, por isso essas peças abrem mil vezes menores.', 'Slicer lesen Millimeter. GLB-, glTF-, FBX-, DAE- und Blender-Dateien rechnen meist in Metern, deshalb öffnen sich solche Teile tausendmal zu klein.', 'スライサーはミリメートル単位です。GLB、glTF、FBX、DAE、Blender のファイルは多くの場合メートル単位なので、そのままでは1000分の1の大きさで開きます。'],
  'New size': ['Tamaño nuevo', 'Novo tamanho', 'Neue Größe', '新しいサイズ'],
  'This file counts in metres. For 3D printing, choose m → mm.': ['Este archivo mide en metros. Para imprimir en 3D, elige m → mm.', 'Este arquivo mede em metros. Para imprimir em 3D, escolha m → mm.', 'Diese Datei rechnet in Metern. Wähle für den 3D-Druck m → mm.', 'このファイルはメートル単位です。3Dプリントするときは「m → mm」を選んでください。'],
  Direction: ['Dirección', 'Direção', 'Richtung', '方向'],
  'The axis the plane cuts across.': ['El eje que atraviesa el plano de corte.', 'O eixo que o plano de corte atravessa.', 'Die Achse, die die Ebene schneidet.', '平面が切る軸です。'],
  Position: ['Posición', 'Posição', 'Position', '位置'],
  'Where the plane sits, from one end to the other.': ['Dónde está el plano, de un extremo al otro.', 'Onde fica o plano, de uma ponta à outra.', 'Wo die Ebene liegt, von einem Ende zum anderen.', '端から端までの間で、平面を置く位置です。'],
  'Close the cut': ['Cerrar el corte', 'Fechar o corte', 'Schnitt schließen', '断面をふさぐ'],
  'Fills both cut faces. Needs a watertight model.': ['Rellena las dos caras del corte. Necesita un modelo estanco.', 'Preenche as duas faces do corte. Precisa de um modelo estanque.', 'Füllt beide Schnittflächen. Braucht ein wasserdichtes Modell.', '両方の断面をふさぎます。水密なモデルが必要です。'],
  'The model is open, so the cut stays open too.': ['El modelo está abierto, así que el corte también queda abierto.', 'O modelo está aberto, por isso o corte também fica aberto.', 'Das Modell ist offen, deshalb bleibt auch der Schnitt offen.', 'モデルが開いているため、断面も開いたままです。'],
  Result: ['Resultado', 'Resultado', 'Ergebnis', '結果'],
  'Cut takes the tool out of the model, Join makes one closed body, Overlap keeps what both share.': ['Restar quita el segundo modelo del primero, Unir crea un solo cuerpo cerrado e Intersección conserva la parte común.', 'Subtrair tira o segundo modelo do primeiro, Juntar cria um único corpo fechado e Interseção mantém a parte em comum.', 'Abziehen nimmt das zweite Modell vom ersten weg, Verbinden macht einen geschlossenen Körper, Schnittmenge behält den gemeinsamen Teil.', '「差分」は1つ目から2つ目を切り抜き、「結合」は1つの閉じた形にし、「交差」は重なる部分だけを残します。'],
  Cut: ['Restar', 'Subtrair', 'Abziehen', '差分'],
  Join: ['Unir', 'Juntar', 'Verbinden', '結合'],
  Overlap: ['Intersección', 'Interseção', 'Schnittmenge', '交差'],
  'Nothing is left. Move the models so that they overlap.': ['No queda nada. Mueve los modelos para que se solapen.', 'Não sobrou nada. Mova os modelos para que se sobreponham.', 'Es bleibt nichts übrig. Verschiebe die Modelle, bis sie sich überschneiden.', '何も残りません。モデルが重なるように動かしてください。'],
  'Nothing left that can be fixed.': ['No queda nada que se pueda corregir.', 'Não há mais nada que possa ser corrigido.', 'Es gibt nichts mehr, was sich beheben lässt.', '直せる問題はもうありません。'],
  'This file could not be read as a 3D model.': ['Este archivo no se pudo leer como modelo 3D.', 'Não foi possível ler este arquivo como modelo 3D.', 'Diese Datei ließ sich nicht als 3D-Modell lesen.', 'このファイルは3Dモデルとして読み込めませんでした。'],
  'This model is too large for the browser. The Rust library handles it.': ['Este modelo es demasiado grande para el navegador. La biblioteca de Rust puede con él.', 'Este modelo é grande demais para o navegador. A biblioteca Rust dá conta dele.', 'Dieses Modell ist zu groß für den Browser. Die Rust-Bibliothek schafft es.', 'このモデルはブラウザには大きすぎます。Rust ライブラリなら処理できます。'],
  'This needs a watertight model. Try Make watertight first.': ['Hace falta un modelo estanco. Repáralo primero.', 'É preciso um modelo estanque. Repare-o primeiro.', 'Dafür braucht es ein wasserdichtes Modell. Repariere es zuerst.', '水密なモデルが必要です。先に修復してください。'],
  'The mesh engine could not start in this browser.': ['El motor de mallas no pudo iniciarse en este navegador.', 'O motor de malhas não pôde iniciar neste navegador.', 'Die Rechenmaschine konnte in diesem Browser nicht starten.', 'このブラウザではメッシュエンジンを起動できませんでした。'],
  'STEP and IGES hold curved surfaces, not triangles. Save the part as 3MF or STL in your CAD program first.': ['STEP e IGES contienen superficies curvas, no triángulos. Guarda primero la pieza como 3MF o STL en tu programa de CAD.', 'STEP e IGES contêm superfícies curvas, não triângulos. Salve primeiro a peça como 3MF ou STL no seu programa de CAD.', 'STEP und IGES enthalten gewölbte Flächen, keine Dreiecke. Speichere das Teil zuerst im CAD-Programm als 3MF oder STL.', 'STEP と IGES は三角形ではなく曲面のデータです。先に CAD ソフトで 3MF か STL として保存してください。'],
  'USDZ can be saved here, but not opened yet.': ['Aquí se puede guardar USDZ, pero todavía no abrirlo.', 'Aqui dá para salvar USDZ, mas ainda não abrir.', 'USDZ lässt sich hier speichern, aber noch nicht öffnen.', 'USDZ は保存できますが、まだ開けません。'],
  'A .bin belongs to a .gltf file. Open both together.': ['Un .bin pertenece a un archivo .gltf. Abre los dos juntos.', 'Um .bin pertence a um arquivo .gltf. Abra os dois juntos.', 'Eine .bin gehört zu einer .gltf-Datei. Öffne beide zusammen.', '.bin は .gltf ファイルの一部です。両方を一緒に開いてください。'],
  'This file has no triangles.': ['Este archivo no tiene triángulos.', 'Este arquivo não tem triângulos.', 'Diese Datei enthält keine Dreiecke.', 'このファイルには三角形がありません。'],
  'This Blender file has curves or text, but no mesh. Convert them to a mesh in Blender first.': ['Este archivo de Blender tiene curvas o texto, pero ninguna malla. Conviértelos primero en malla en Blender.', 'Este arquivo do Blender tem curvas ou texto, mas nenhuma malha. Converta-os primeiro em malha no Blender.', 'Diese Blender-Datei enthält Kurven oder Text, aber kein Netz. Wandle sie zuerst in Blender in ein Netz um.', 'この Blender ファイルにはカーブやテキストがありますが、メッシュがありません。先に Blender でメッシュに変換してください。'],
  'There is no 3D model in this ZIP.': ['No hay ningún modelo 3D en este ZIP.', 'Não há nenhum modelo 3D neste ZIP.', 'In diesem ZIP ist kein 3D-Modell.', 'この ZIP には3Dモデルがありません。'],
  'This tool needs WebGL 2, which is switched off in this browser.': ['Esta herramienta necesita WebGL 2, que está desactivado en este navegador.', 'Esta ferramenta precisa do WebGL 2, que está desativado neste navegador.', 'Dieses Werkzeug braucht WebGL 2, das in diesem Browser ausgeschaltet ist.', 'このツールには WebGL 2 が必要ですが、このブラウザでは無効になっています。'],
};

const MISSING: Record<string, Words> = {
  modifiers: ['Sin los modificadores: aplícalos en Blender para incluirlos.', 'Sem os modificadores: aplique-os no Blender para incluí-los.', 'Ohne Modifikatoren: Wende sie in Blender an, damit sie dabei sind.', 'モディファイアは含まれていません。含めるには Blender で適用してください。'],
  'curves and text': ['Sin curvas ni texto: conviértelos en malla en Blender para incluirlos.', 'Sem curvas nem texto: converta-os em malha no Blender para incluí-los.', 'Ohne Kurven und Text: Wandle sie in Blender in ein Netz um, damit sie dabei sind.', 'カーブとテキストは含まれていません。含めるには Blender でメッシュに変換してください。'],
  'modifiers, curves and text': ['Sin modificadores, curvas ni texto: aplícalos o conviértelos en Blender para incluirlos.', 'Sem modificadores, curvas nem texto: aplique ou converta tudo no Blender para incluir.', 'Ohne Modifikatoren, Kurven und Text: Wende sie in Blender an oder wandle sie um, damit sie dabei sind.', 'モディファイア、カーブ、テキストは含まれていません。含めるには Blender で適用または変換してください。'],
};

/** What Repair did: one and several. */
const DONE: Record<string, [one: Words, many: Words]> = {
  'closed hole': [['{n} agujero cerrado', '{n} furo fechado', '{n} Loch geschlossen', '{n}個の穴をふさぎました'], ['{n} agujeros cerrados', '{n} furos fechados', '{n} Löcher geschlossen', '{n}個の穴をふさぎました']],
  'turned face': [['{n} cara orientada', '{n} face virada', '{n} Fläche gedreht', '{n}枚の面を反転しました'], ['{n} caras orientadas', '{n} faces viradas', '{n} Flächen gedreht', '{n}枚の面を反転しました']],
  'removed duplicate': [['{n} duplicado eliminado', '{n} duplicata removida', '{n} Duplikat entfernt', '{n}個の重複を削除しました'], ['{n} duplicados eliminados', '{n} duplicatas removidas', '{n} Duplikate entfernt', '{n}個の重複を削除しました']],
};

/** English text to the language's; undefined when there is nothing to change. */
export function translator(code: LocaleCode): (text: string) => string | undefined {
  const at = LANGUAGES.indexOf(code);
  // 1,234.5 is 1.234,5 in the other three.
  const figures = (s: string) => (code === 'ja' ? s : s.replace(/\d[\d,.]*/g, (n) => n.replace(/[.,]/g, (c) => (c === ',' ? '.' : ','))));
  const pick = (one: string, many: string, n: string) => (n === '1' ? one : many);
  const say = (...words: Words) => words[at];
  const known = (s: string): string | undefined => TEXT[s]?.[at];
  const triangles = (n: string) => (code === 'ja' ? `三角形 ${n}個` : `${figures(n)}${say(pick(' triángulo', ' triángulos', n), pick(' triângulo', ' triângulos', n), pick(' Dreieck', ' Dreiecke', n), '')}`);

  const patterns: [RegExp, (...parts: string[]) => string | undefined][] = [
    [/^([\d,]+) triangles?$/, triangles],
    [/^(Sample|Model|Tool), ([\d,]+) triangles?$/, (label, n) => `${known(label)}${say(', ', ', ', ', ', '、')}${triangles(n)}`],
    [/^(.+) or WRL, up to 256 MB\. You can also drop it on the page\.$/, (list) => say(`${list} o WRL, hasta 256 MB. También puedes soltarlo en la página.`, `${list} ou WRL, até 256 MB. Você também pode soltar o arquivo na página.`, `${list} oder WRL, bis 256 MB. Du kannst die Datei auch auf die Seite ziehen.`, `${list.replace(/, /g, '、')}、WRL に対応（256 MB まで）。ページにドロップしても開けます。`)],
    [/^Grid (.+)$/, (size) => `${say('Cuadrícula', 'Grade', 'Raster', 'グリッド')} ${figures(size)}`],
    [/^Reading (.+)…$/, (name) => say(`Leyendo ${name}…`, `Lendo ${name}…`, `${name} wird gelesen…`, `${name} を読み込み中…`)],
    [/^Working… (\d+) s$/, (s) => say(`Calculando… ${s} s`, `Calculando… ${s} s`, `Rechnet… ${s} s`, `計算中… ${s} 秒`)],
    [/^Working… (\d+) of about (\d+) s$/, (s, of) => say(`Calculando… ${s} de unos ${of} s`, `Calculando… ${s} de cerca de ${of} s`, `Rechnet… ${s} von etwa ${of} s`, `計算中… 約 ${of} 秒のうち ${s} 秒`)],
    [/^“(.+)” has open edges, and this tool needs a watertight one\.$/, (name) => {
      const n = known(name) ?? name;
      return say(`«${n}» tiene aristas abiertas y la herramienta necesita un modelo estanco.`, `“${n}” tem arestas abertas e a ferramenta precisa de um modelo estanque.`, `„${n}“ hat offene Kanten, das Werkzeug braucht ein wasserdichtes Modell.`, `「${n}」には開いた辺があります。このツールには水密なモデルが必要です。`);
    }],
    [/^Save ([\d,]+) parts( \(ZIP\))?$/, (n, zip = '') => say(`Guardar ${n} partes${zip}`, `Salvar ${n} partes${zip}`, `${n} Teile speichern${zip}`, `${n}個のパーツを保存${zip}`)],
    [/^Save (STL|3MF|OBJ|PLY|GLB|GLTF|USDZ)$/, (format) => say(`Guardar ${format}`, `Salvar ${format}`, `${format} speichern`, `${format} を保存`)],
    [/^Without (.+): apply or convert them in Blender to include them\.( This file counts in metres\. .+)?$/, (what, metres) => MISSING[what] && [MISSING[what][at], metres && known(metres.trim())].filter(Boolean).join(' ')],
    [/^((?:closed|turned|removed) [\d,]+ (?:hole|face|duplicate)s?(?:, (?:closed|turned|removed) [\d,]+ (?:hole|face|duplicate)s?)*)\.$/i, (list) => {
      const done = list.split(', ').map((part) => {
        const [verb, n, what] = part.toLowerCase().split(' ');
        return DONE[`${verb} ${what.replace(/s$/, '')}`][n === '1' ? 0 : 1][at].replace('{n}', figures(n));
      });
      return `${done.join(say(', ', ', ', ', ', '。'))}${say('.', '.', '.', '。')}`;
    }],
    [/^([\d,.]+(?: × [\d,.]+)*(?: ?(?:ms|s|%))?)$/, figures],
  ];

  return (text): string | undefined => {
    const [, before, words, after] = /^(\s*)([\s\S]*?)(\s*)$/.exec(text)!;
    if (!words) return;
    let out: string | undefined = known(words);
    for (const [pattern, change] of patterns) {
      if (out !== undefined) break;
      const match = pattern.exec(words);
      if (match) out = change(...match.slice(1));
    }
    return out === undefined || out === words ? undefined : `${before}${out}${after}`;
  };
}

const ATTRIBUTES = ['data-tip', 'aria-label', 'aria-valuetext', 'title'];

/** Keeps everything inside `root` in the language, whatever the tool writes there. */
export function translate(root: HTMLElement, code: LocaleCode) {
  const words = translator(code);
  // What was written here, so that it is not read as English again.
  const texts = new WeakMap<Node, string>();
  const attributes = new WeakMap<Element, Map<string, string>>();
  const foreign = (el: Element | null) => !!el?.closest('[translate="no"]');
  const text = (node: Node) => {
    const now = node.nodeValue!;
    if (texts.get(node) === now || foreign(node.parentElement)) return;
    const next = words(now);
    if (next === undefined) return;
    texts.set(node, next);
    node.nodeValue = next;
  };
  const attribute = (el: Element, name: string) => {
    const now = el.getAttribute(name);
    const done = attributes.get(el) ?? new Map<string, string>();
    if (!now || done.get(name) === now || foreign(el)) return;
    const next = words(now);
    if (next === undefined) return;
    attributes.set(el, done.set(name, next));
    el.setAttribute(name, next);
  };
  const all = (node: Node) => {
    if (node.nodeType === Node.TEXT_NODE) return text(node);
    if (!(node instanceof Element)) return;
    for (const name of ATTRIBUTES) attribute(node, name);
    node.childNodes.forEach(all);
  };
  new MutationObserver((changes) => {
    for (const c of changes) {
      if (c.type === 'characterData') text(c.target);
      else if (c.type === 'attributes') attribute(c.target as Element, c.attributeName!);
      else c.addedNodes.forEach(all);
    }
  }).observe(root, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRIBUTES });
  all(root);
}
