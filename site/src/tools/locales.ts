// The tools people search for most, in other languages: /es/, /pt/, /de/ and
// /ja/, each with one page per tool. The English pages stay the source; what a
// tool can do is in catalog.ts, so a change there belongs here too. The words
// inside a running tool are in interface-text.ts.

export type LocaleCode = 'es' | 'pt' | 'de' | 'ja';
type LocalTool = 'repair' | 'convert' | 'split' | 'boolean';

interface PageText {
  /** /<language>/<slug>/ */
  slug: string;
  /** The short name, on cards. */
  name: string;
  tip: string;
  title: string;
  search: string;
  description: string;
  how: { title: string; steps: string[] };
  faq: [question: string, answer: string][];
}

export interface Locale {
  code: LocaleCode;
  /** The language's own name. */
  name: string;
  og: string;
  ui: {
    skip: string; home: string; docs: string; guides: string; tools: string; benchmarks: string; compare: string; licenses: string; privacy: string; support: string; contact: string;
    darkMode: string;
    freeTools: string; stays: string; canvas: string; noScript: string; questions: string; more: string; openEditor: string; allEnglish: string; languages: string; library: string; drop: string;
    uploaded: [question: string, answer: string];
  };
  hub: { title: string; search: string; description: string; lead: string };
  tools: Record<LocalTool, PageText>;
  editor: PageText & { lead: string; picture: string };
}

export const LOCAL_TOOLS: LocalTool[] = ['repair', 'convert', 'split', 'boolean'];

export const locales: Locale[] = [
  {
    code: 'es', name: 'Español', og: 'es_ES',
    ui: {
      skip: 'Ir al contenido', home: 'Inicio', docs: 'Documentación', guides: 'Guías', tools: 'Herramientas', benchmarks: 'Mediciones', compare: 'Comparar', licenses: 'Licencias', privacy: 'Privacidad', support: 'Apoyar', contact: 'Crater es una biblioteca de {uverse}. Contacto:',
      darkMode: 'Modo oscuro',
      freeTools: 'Herramientas gratis', stays: 'Tu archivo no sale de tu dispositivo.', canvas: 'Vista 3D del modelo', noScript: 'Esta herramienta necesita JavaScript: el trabajo se hace en tu navegador.', questions: 'Preguntas', more: 'Más herramientas gratis', openEditor: 'Abrir el editor', allEnglish: 'Todas las herramientas, en inglés', languages: 'Idiomas', library: 'La misma operación es una función de Crater, nuestra biblioteca de código abierto para Rust. {docs} (en inglés).', drop: 'Suelta para abrir',
      uploaded: ['¿Se sube mi archivo?', 'No. El modelo se lee y se modifica en tu navegador y nunca sale de tu dispositivo.'],
    },
    hub: {
      title: 'Herramientas 3D gratis',
      search: 'Herramientas 3D gratis en tu navegador: STL, 3MF, OBJ y GLB',
      description: 'Repara, convierte, corta, une y edita archivos STL, 3MF, OBJ y GLB en tu navegador. Gratis, sin subir archivos y sin cuenta.',
      lead: 'Abre un modelo 3D, cámbialo y guárdalo. Todo funciona en tu navegador y tus archivos no salen de tu dispositivo.',
    },
    tools: {
      repair: {
        slug: 'reparar-stl', name: 'Reparar',
        tip: 'Cierra agujeros planos, elimina caras duplicadas y orienta las caras hacia fuera.',
        title: 'Reparar un archivo STL',
        search: 'Reparar STL online gratis, sin subir el archivo',
        description: 'Arregla un STL, OBJ o PLY dañado en tu navegador: cierra agujeros, elimina caras duplicadas y corrige caras invertidas. Gratis, sin subirlo y sin cuenta.',
        how: { title: 'Cómo reparar un STL', steps: ['Abre tu archivo o suéltalo en la página.', 'La reparación empieza sola. Debajo del modelo lees qué se ha corregido.', 'Pulsa Antes para comparar el resultado con el original.', 'Elige un formato, por ejemplo STL o 3MF, y guarda el archivo.'] },
        faq: [
          ['¿Qué problemas corrige?', 'Conecta vértices sueltos, elimina caras duplicadas, cierra agujeros planos y orienta hacia fuera las caras invertidas. Un agujero curvo no tiene una única forma correcta, así que se queda abierto.'],
          ['¿Y si queda un agujero curvo?', 'Usa la herramienta «Make an STL watertight» (en inglés). También cierra los agujeros curvos, por ejemplo la base abierta de un escaneo.'],
          ['¿Aceptará mi laminador el resultado?', 'Los laminadores comprueban que cada arista tenga exactamente dos caras que coincidan en qué lado es el exterior. Un modelo así es estanco. Las paredes demasiado finas no se modifican.'],
        ],
      },
      convert: {
        slug: 'convertidor-3d', name: 'Convertir',
        tip: 'Abre STL, 3MF, OBJ, PLY, GLB, FBX, BLEND y más. Guarda en STL, 3MF, OBJ, PLY, GLB, glTF o USDZ.',
        title: 'Convertidor de archivos 3D',
        search: 'Convertidor 3D gratis: 3MF, GLB, FBX, BLEND y OBJ a STL',
        description: 'Convierte 3MF a STL, GLB a STL, OBJ a STL, BLEND a STL, STL a OBJ o GLB a USDZ. Gratis y en tu navegador, sin subir archivos y sin cuenta.',
        how: { title: 'Cómo convertir un archivo 3D', steps: ['Abre tu archivo o suéltalo en la página.', 'Si viene de Blender o de un juego, elige m → mm para imprimirlo en 3D.', 'Elige el formato nuevo: STL, 3MF, OBJ, PLY, GLB, glTF o USDZ.', 'Pulsa Guardar.'] },
        faq: [
          ['¿Qué archivos puede abrir?', 'STL, 3MF, OBJ, PLY, GLB, glTF, FBX, Blender (.blend), Collada (.dae), 3DS, AMF, OFF y VRML (.wrl), también dentro de un ZIP. Guarda en STL, 3MF, OBJ, PLY, GLB, glTF y USDZ.'],
          ['¿Puede abrir STEP o USDZ?', 'No. STEP contiene superficies curvas de CAD y necesita un programa de CAD. USDZ se puede guardar, pero todavía no abrir.'],
          ['¿Se conservan los colores y las texturas?', 'No. Solo se convierten la forma y los nombres de los objetos, sin colores, texturas, huesos ni animación.'],
          ['¿Por qué mi modelo impreso sale diminuto?', 'Los archivos GLB, FBX y de Blender suelen medir en metros, y los laminadores en milímetros. Elige m → mm antes de guardar.'],
        ],
      },
      split: {
        slug: 'cortar-stl', name: 'Cortar',
        tip: 'Corta con un plano y deja dos mitades cerradas.',
        title: 'Cortar un modelo en dos',
        search: 'Cortar un STL online: divide un modelo 3D en partes',
        description: 'Corta un modelo 3D en dos mitades con un plano, cierra ambos cortes y guarda cada parte. Para imprimir piezas grandes en impresoras pequeñas. Gratis.',
        how: { title: 'Cómo dividir un STL', steps: ['Abre tu archivo o suéltalo en la página.', 'Elige la dirección X, Y o Z y mueve la posición del corte.', 'Deja activado Cerrar el corte para que ambas mitades queden cerradas.', 'Guarda las partes. En STL recibes un ZIP con un archivo por parte.'] },
        faq: [
          ['¿Se pueden imprimir las mitades?', 'Sí. Con Cerrar el corte activado, un modelo estanco da dos mitades estancas.'],
          ['¿Puedo cortar más de una vez?', 'Guarda una mitad y ábrela de nuevo, o usa el editor, donde todas las partes quedan en la escena.'],
          ['¿Por qué queda abierto el corte?', 'El modelo tiene agujeros. Repáralo primero y corta después.'],
        ],
      },
      boolean: {
        slug: 'unir-stl', name: 'Unir y restar',
        tip: 'Resta un modelo de otro, los une o conserva la parte común.',
        title: 'Unir o restar modelos 3D',
        search: 'Unir archivos STL online o restar uno de otro, gratis',
        description: 'Combina dos modelos 3D en tu navegador: únelos en una sola malla cerrada, resta uno del otro o conserva solo la parte común. STL, OBJ, PLY y GLB. Gratis.',
        how: { title: 'Cómo unir dos STL', steps: ['Abre el primer modelo y después el segundo.', 'Mueve, gira o escala el segundo modelo hasta que esté en su sitio.', 'Elige Restar, Unir o Intersección.', 'Guarda el resultado como un solo archivo.'] },
        faq: [
          ['¿Por qué deben ser estancos los dos modelos?', 'Para cortar hay que saber qué queda dentro. Repara primero un modelo abierto.'],
          ['¿El resultado queda cerrado?', 'Dos modelos cerrados que no se cruzan a sí mismos dan un resultado cerrado.'],
          ['¿Puedo restar una forma sencilla?', 'Sí. Como segundo modelo puedes elegir una esfera, un cubo, un cilindro, un cono o un toro.'],
        ],
      },
    },
    editor: {
      slug: 'editor-stl', name: 'Editor',
      tip: 'Todas las herramientas en un solo espacio 3D.',
      title: 'Editor STL online',
      search: 'Editor STL online gratis: edita STL, 3MF, OBJ y GLB',
      description: 'Edita archivos STL, 3MF, OBJ y GLB online: mueve, escala y corta objetos, edita vértices y caras, repara, simplifica, ahueca y exporta. Gratis y sin cuenta.',
      lead: 'Mueve, gira y escala objetos, edita vértices, aristas y caras, y guarda tus proyectos en el navegador. Los menús del editor están en inglés.',
      picture: 'El editor de Crater con un modelo, sus herramientas y sus ajustes',
      how: { title: 'Qué puedes hacer', steps: ['Abrir STL, 3MF, OBJ, PLY, GLB, FBX, BLEND y más, y colocar varios objetos juntos.', 'Mover vértices, aristas y caras de la malla.', 'Reparar, simplificar, suavizar, ahuecar, cortar y unir modelos.', 'Deshacer cualquier paso y seguir otro día: los proyectos se quedan en tu navegador.', 'Exportar a STL, 3MF, OBJ, PLY, GLB, glTF o USDZ.'] },
      faq: [
        ['¿Tengo que instalar algo?', 'No. El editor se abre en el navegador y no necesita cuenta.'],
        ['¿Es gratis?', 'Sí, es gratis y de código abierto.'],
      ],
    },
  },
  {
    code: 'pt', name: 'Português', og: 'pt_BR',
    ui: {
      skip: 'Ir para o conteúdo', home: 'Início', docs: 'Documentação', guides: 'Guias', tools: 'Ferramentas', benchmarks: 'Medições', compare: 'Comparar', licenses: 'Licenças', privacy: 'Privacidade', support: 'Apoiar', contact: 'O Crater é uma biblioteca da {uverse}. Contato:',
      darkMode: 'Modo escuro',
      freeTools: 'Ferramentas grátis', stays: 'Seu arquivo não sai do seu dispositivo.', canvas: 'Vista 3D do modelo', noScript: 'Esta ferramenta precisa de JavaScript: o trabalho é feito no seu navegador.', questions: 'Perguntas', more: 'Mais ferramentas grátis', openEditor: 'Abrir o editor', allEnglish: 'Todas as ferramentas, em inglês', languages: 'Idiomas', library: 'A mesma operação é uma função do Crater, nossa biblioteca de código aberto para Rust. {docs} (em inglês).', drop: 'Solte para abrir',
      uploaded: ['Meu arquivo é enviado?', 'Não. O modelo é lido e alterado no seu navegador e nunca sai do seu dispositivo.'],
    },
    hub: {
      title: 'Ferramentas 3D grátis',
      search: 'Ferramentas 3D grátis no navegador: STL, 3MF, OBJ e GLB',
      description: 'Repare, converta, corte, junte e edite arquivos STL, 3MF, OBJ e GLB no seu navegador. Grátis, sem enviar arquivos e sem conta.',
      lead: 'Abra um modelo 3D, altere e salve. Tudo funciona no seu navegador e seus arquivos não saem do seu dispositivo.',
    },
    tools: {
      repair: {
        slug: 'reparar-stl', name: 'Reparar',
        tip: 'Fecha furos planos, remove faces duplicadas e vira as faces para fora.',
        title: 'Reparar um arquivo STL',
        search: 'Reparar STL online grátis, sem enviar o arquivo',
        description: 'Conserte um STL, OBJ ou PLY com defeito no navegador: feche furos, remova faces duplicadas e corrija faces invertidas. Grátis, sem envio e sem conta.',
        how: { title: 'Como reparar um STL', steps: ['Abra seu arquivo ou solte-o na página.', 'O reparo começa sozinho. Abaixo do modelo você lê o que foi corrigido.', 'Clique em Antes para comparar o resultado com o original.', 'Escolha um formato, por exemplo STL ou 3MF, e salve o arquivo.'] },
        faq: [
          ['Quais problemas ele corrige?', 'Ele conecta vértices soltos, remove faces duplicadas, fecha furos planos e vira para fora as faces invertidas. Um furo curvo não tem uma única forma certa, por isso continua aberto.'],
          ['E se sobrar um furo curvo?', 'Use a ferramenta “Make an STL watertight” (em inglês). Ela também fecha furos curvos, como a base aberta de um escaneamento.'],
          ['Meu fatiador vai aceitar o resultado?', 'Os fatiadores verificam se cada aresta tem exatamente duas faces que concordam sobre qual lado é o de fora. Um modelo assim é estanque. Paredes finas demais não são alteradas.'],
        ],
      },
      convert: {
        slug: 'conversor-3d', name: 'Converter',
        tip: 'Abre STL, 3MF, OBJ, PLY, GLB, FBX, BLEND e mais. Salva em STL, 3MF, OBJ, PLY, GLB, glTF ou USDZ.',
        title: 'Conversor de arquivos 3D',
        search: 'Conversor 3D grátis: 3MF, GLB, FBX, BLEND e OBJ para STL',
        description: 'Converta 3MF para STL, GLB para STL, OBJ para STL, BLEND para STL, STL para OBJ ou GLB para USDZ. Grátis, no navegador, sem envio e sem conta.',
        how: { title: 'Como converter um arquivo 3D', steps: ['Abra seu arquivo ou solte-o na página.', 'Se ele vem do Blender ou de um jogo, escolha m → mm para imprimir em 3D.', 'Escolha o novo formato: STL, 3MF, OBJ, PLY, GLB, glTF ou USDZ.', 'Clique em Salvar.'] },
        faq: [
          ['Quais arquivos ele abre?', 'STL, 3MF, OBJ, PLY, GLB, glTF, FBX, Blender (.blend), Collada (.dae), 3DS, AMF, OFF e VRML (.wrl), também dentro de um ZIP. Salva em STL, 3MF, OBJ, PLY, GLB, glTF e USDZ.'],
          ['Ele abre STEP ou USDZ?', 'Não. STEP contém superfícies curvas de CAD e precisa de um programa de CAD. USDZ pode ser salvo, mas ainda não aberto.'],
          ['As cores e texturas são mantidas?', 'Não. Só a forma e os nomes dos objetos são convertidos, sem cores, texturas, ossos ou animação.'],
          ['Por que meu modelo impresso fica minúsculo?', 'Arquivos GLB, FBX e do Blender costumam medir em metros, e os fatiadores em milímetros. Escolha m → mm antes de salvar.'],
        ],
      },
      split: {
        slug: 'cortar-stl', name: 'Cortar',
        tip: 'Corta com um plano e deixa duas metades fechadas.',
        title: 'Cortar um modelo em dois',
        search: 'Cortar STL online: divida um modelo 3D em partes',
        description: 'Corte um modelo 3D em duas metades com um plano, feche os dois cortes e salve cada parte. Para imprimir peças grandes em impressoras pequenas. Grátis.',
        how: { title: 'Como dividir um STL', steps: ['Abra seu arquivo ou solte-o na página.', 'Escolha a direção X, Y ou Z e mova a posição do corte.', 'Deixe Fechar o corte ativado para que as duas metades fiquem fechadas.', 'Salve as partes. Em STL você recebe um ZIP com um arquivo por parte.'] },
        faq: [
          ['Dá para imprimir as metades?', 'Sim. Com Fechar o corte ativado, um modelo estanque gera duas metades estanques.'],
          ['Posso cortar mais de uma vez?', 'Salve uma metade e abra de novo, ou use o editor, onde todas as partes ficam na cena.'],
          ['Por que o corte fica aberto?', 'O modelo tem furos. Repare primeiro e corte depois.'],
        ],
      },
      boolean: {
        slug: 'juntar-stl', name: 'Juntar e subtrair',
        tip: 'Subtrai um modelo do outro, junta os dois ou mantém a parte em comum.',
        title: 'Juntar ou subtrair modelos 3D',
        search: 'Juntar arquivos STL online ou subtrair um do outro, grátis',
        description: 'Combine dois modelos 3D no navegador: junte os dois em uma única malha fechada, subtraia um do outro ou mantenha só a parte em comum. Grátis.',
        how: { title: 'Como juntar dois STL', steps: ['Abra o primeiro modelo e depois o segundo.', 'Mova, gire ou redimensione o segundo modelo até ficar no lugar.', 'Escolha Subtrair, Juntar ou Interseção.', 'Salve o resultado como um único arquivo.'] },
        faq: [
          ['Por que os dois modelos precisam ser estanques?', 'Para cortar é preciso saber o que fica dentro. Repare primeiro um modelo aberto.'],
          ['O resultado fica fechado?', 'Dois modelos fechados que não cruzam a si mesmos geram um resultado fechado.'],
          ['Posso subtrair uma forma simples?', 'Sim. Como segundo modelo você pode escolher uma esfera, um cubo, um cilindro, um cone ou um toro.'],
        ],
      },
    },
    editor: {
      slug: 'editor-stl', name: 'Editor',
      tip: 'Todas as ferramentas em um só espaço 3D.',
      title: 'Editor de STL online',
      search: 'Editor de STL online grátis: edite STL, 3MF, OBJ e GLB',
      description: 'Edite arquivos STL, 3MF, OBJ e GLB online: mova, escale e corte objetos, edite vértices e faces, repare, simplifique, esvazie e exporte. Grátis, sem conta.',
      lead: 'Mova, gire e redimensione objetos, edite vértices, arestas e faces e guarde seus projetos no navegador. Os menus do editor estão em inglês.',
      picture: 'O editor do Crater com um modelo, as ferramentas e os ajustes',
      how: { title: 'O que você pode fazer', steps: ['Abrir STL, 3MF, OBJ, PLY, GLB, FBX, BLEND e mais, e posicionar vários objetos juntos.', 'Mover vértices, arestas e faces da malha.', 'Reparar, simplificar, suavizar, esvaziar, cortar e juntar modelos.', 'Desfazer qualquer passo e continuar outro dia: os projetos ficam no seu navegador.', 'Exportar para STL, 3MF, OBJ, PLY, GLB, glTF ou USDZ.'] },
      faq: [
        ['Preciso instalar alguma coisa?', 'Não. O editor abre no navegador e não precisa de conta.'],
        ['É grátis?', 'Sim, é grátis e de código aberto.'],
      ],
    },
  },
  {
    code: 'de', name: 'Deutsch', og: 'de_DE',
    ui: {
      skip: 'Zum Inhalt', home: 'Start', docs: 'Doku', guides: 'Anleitungen', tools: 'Werkzeuge', benchmarks: 'Messwerte', compare: 'Vergleich', licenses: 'Lizenzen', privacy: 'Datenschutz', support: 'Unterstützen', contact: 'Crater ist eine Bibliothek von {uverse}. Kontakt:',
      darkMode: 'Dunkler Modus',
      freeTools: 'Kostenlose Werkzeuge', stays: 'Deine Datei bleibt auf deinem Gerät.', canvas: '3D-Ansicht des Modells', noScript: 'Dieses Werkzeug braucht JavaScript: Die Arbeit passiert in deinem Browser.', questions: 'Fragen', more: 'Weitere kostenlose Werkzeuge', openEditor: 'Editor öffnen', allEnglish: 'Alle Werkzeuge, auf Englisch', languages: 'Sprachen', library: 'Dieselbe Operation ist eine Funktion in Crater, unserer quelloffenen Rust-Bibliothek. {docs} (auf Englisch).', drop: 'Zum Öffnen loslassen',
      uploaded: ['Wird meine Datei hochgeladen?', 'Nein. Das Modell wird in deinem Browser gelesen und geändert und verlässt dein Gerät nie.'],
    },
    hub: {
      title: 'Kostenlose 3D-Werkzeuge',
      search: 'Kostenlose 3D-Werkzeuge im Browser: STL, 3MF, OBJ und GLB',
      description: 'STL-, 3MF-, OBJ- und GLB-Dateien im Browser reparieren, umwandeln, schneiden, verbinden und bearbeiten. Kostenlos, ohne Upload und ohne Konto.',
      lead: 'Öffne ein 3D-Modell, ändere es und speichere es wieder. Alles läuft in deinem Browser, und deine Dateien bleiben auf deinem Gerät.',
    },
    tools: {
      repair: {
        slug: 'stl-reparieren', name: 'Reparieren',
        tip: 'Schließt flache Löcher, entfernt doppelte Flächen und dreht Flächen nach außen.',
        title: 'STL-Datei reparieren',
        search: 'STL reparieren: online, kostenlos und ohne Upload',
        description: 'Repariere eine kaputte STL, OBJ oder PLY im Browser: Löcher schließen, doppelte Flächen entfernen, verdrehte Flächen umdrehen. Kostenlos, ohne Upload.',
        how: { title: 'So reparierst du eine STL', steps: ['Öffne deine Datei oder ziehe sie auf die Seite.', 'Die Reparatur startet von selbst. Unter dem Modell steht, was behoben wurde.', 'Mit Vorher vergleichst du das Ergebnis mit dem Original.', 'Wähle ein Format, zum Beispiel STL oder 3MF, und speichere die Datei.'] },
        faq: [
          ['Welche Fehler werden behoben?', 'Lose Ecken werden verbunden, doppelte Flächen entfernt, flache Löcher geschlossen und verdrehte Flächen nach außen gedreht. Für ein gewölbtes Loch gibt es keine eindeutig richtige Form, deshalb bleibt es offen.'],
          ['Was mache ich mit einem gewölbten Loch?', 'Nimm das Werkzeug „Make an STL watertight“ (auf Englisch). Es schließt auch gewölbte Löcher, etwa die offene Unterseite eines Scans.'],
          ['Nimmt mein Slicer das Ergebnis an?', 'Slicer prüfen, ob jede Kante genau zwei Flächen hat, die sich einig sind, wo außen ist. So ein Modell ist wasserdicht. Zu dünne Wände werden nicht verändert.'],
        ],
      },
      convert: {
        slug: '3d-konverter', name: 'Umwandeln',
        tip: 'Öffnet STL, 3MF, OBJ, PLY, GLB, FBX, BLEND und mehr. Speichert als STL, 3MF, OBJ, PLY, GLB, glTF oder USDZ.',
        title: '3D-Dateien umwandeln',
        search: '3D-Konverter kostenlos: 3MF, GLB, FBX, BLEND, OBJ in STL',
        description: '3MF in STL, GLB in STL, OBJ in STL, BLEND in STL, STL in OBJ oder GLB in USDZ umwandeln. Kostenlos im Browser, ohne Upload und ohne Konto.',
        how: { title: 'So wandelst du eine 3D-Datei um', steps: ['Öffne deine Datei oder ziehe sie auf die Seite.', 'Kommt sie aus Blender oder einem Spiel, wähle für den 3D-Druck m → mm.', 'Wähle das neue Format: STL, 3MF, OBJ, PLY, GLB, glTF oder USDZ.', 'Drücke Speichern.'] },
        faq: [
          ['Welche Dateien lassen sich öffnen?', 'STL, 3MF, OBJ, PLY, GLB, glTF, FBX, Blender (.blend), Collada (.dae), 3DS, AMF, OFF und VRML (.wrl), auch in einem ZIP. Gespeichert wird als STL, 3MF, OBJ, PLY, GLB, glTF oder USDZ.'],
          ['Gehen auch STEP oder USDZ?', 'Nein. STEP enthält gewölbte CAD-Flächen und braucht ein CAD-Programm. USDZ lässt sich speichern, aber noch nicht öffnen.'],
          ['Bleiben Farben und Texturen erhalten?', 'Nein. Nur die Form und die Namen der Objekte werden übernommen, ohne Farben, Texturen, Knochen oder Animation.'],
          ['Warum ist mein gedrucktes Modell winzig?', 'GLB-, FBX- und Blender-Dateien rechnen meist in Metern, Slicer in Millimetern. Wähle vor dem Speichern m → mm.'],
        ],
      },
      split: {
        slug: 'stl-schneiden', name: 'Teilen',
        tip: 'Schneidet mit einer Ebene in zwei geschlossene Hälften.',
        title: 'Modell in zwei Teile schneiden',
        search: 'STL teilen: 3D-Modell online in Teile schneiden',
        description: 'Schneide ein 3D-Modell mit einer Ebene in zwei Hälften, schließe beide Schnitte und speichere jeden Teil. So passen große Drucke auf kleine Drucker.',
        how: { title: 'So teilst du eine STL', steps: ['Öffne deine Datei oder ziehe sie auf die Seite.', 'Wähle die Richtung X, Y oder Z und verschiebe die Position des Schnitts.', 'Lass Schnitt schließen an, damit beide Hälften geschlossen sind.', 'Speichere die Teile. Bei STL bekommst du ein ZIP mit einer Datei pro Teil.'] },
        faq: [
          ['Kann ich die Hälften drucken?', 'Ja. Ist Schnitt schließen an, ergibt ein wasserdichtes Modell zwei wasserdichte Hälften.'],
          ['Kann ich mehrmals schneiden?', 'Speichere eine Hälfte und öffne sie wieder, oder nimm den Editor. Dort bleiben alle Teile in der Szene.'],
          ['Warum bleibt der Schnitt offen?', 'Das Modell hat Löcher. Repariere es zuerst und schneide danach.'],
        ],
      },
      boolean: {
        slug: 'stl-verbinden', name: 'Verbinden und abziehen',
        tip: 'Zieht ein Modell vom anderen ab, verbindet beide oder behält den gemeinsamen Teil.',
        title: '3D-Modelle verbinden oder abziehen',
        search: 'STL-Dateien verbinden oder abziehen: online, kostenlos',
        description: 'Verbinde zwei 3D-Modelle im Browser zu einem geschlossenen Körper, ziehe eins vom anderen ab oder behalte nur den gemeinsamen Teil. STL, OBJ, PLY, GLB.',
        how: { title: 'So verbindest du zwei STL-Dateien', steps: ['Öffne das erste Modell und dann das zweite.', 'Verschiebe, drehe oder skaliere das zweite Modell, bis es richtig sitzt.', 'Wähle Abziehen, Verbinden oder Schnittmenge.', 'Speichere das Ergebnis als eine Datei.'] },
        faq: [
          ['Warum müssen beide Modelle wasserdicht sein?', 'Beim Schneiden muss klar sein, was innen ist. Repariere ein offenes Modell zuerst.'],
          ['Ist das Ergebnis geschlossen?', 'Zwei geschlossene Modelle, die sich nicht selbst durchdringen, ergeben ein geschlossenes Ergebnis.'],
          ['Kann ich eine einfache Form abziehen?', 'Ja. Als zweites Modell kannst du eine Kugel, einen Würfel, einen Zylinder, einen Kegel oder einen Torus wählen.'],
        ],
      },
    },
    editor: {
      slug: 'stl-editor', name: 'Editor',
      tip: 'Alle Werkzeuge in einem 3D-Arbeitsbereich.',
      title: 'STL-Editor online',
      search: 'STL-Editor online: STL, 3MF, OBJ und GLB bearbeiten',
      description: 'STL-, 3MF-, OBJ- und GLB-Dateien online bearbeiten: Objekte verschieben und schneiden, Ecken und Flächen ändern, reparieren, aushöhlen. Kostenlos, ohne Konto.',
      lead: 'Verschiebe, drehe und skaliere Objekte, bearbeite Ecken, Kanten und Flächen und behalte deine Projekte im Browser. Die Menüs des Editors sind auf Englisch.',
      picture: 'Der Crater-Editor mit einem Modell, seinen Werkzeugen und Einstellungen',
      how: { title: 'Was du machen kannst', steps: ['STL, 3MF, OBJ, PLY, GLB, FBX, BLEND und mehr öffnen und mehrere Objekte zusammen anordnen.', 'Ecken, Kanten und Flächen des Netzes verschieben.', 'Modelle reparieren, vereinfachen, glätten, aushöhlen, schneiden und verbinden.', 'Jeden Schritt rückgängig machen und später weiterarbeiten: Projekte bleiben in deinem Browser.', 'Als STL, 3MF, OBJ, PLY, GLB, glTF oder USDZ exportieren.'] },
      faq: [
        ['Muss ich etwas installieren?', 'Nein. Der Editor öffnet sich im Browser und braucht kein Konto.'],
        ['Ist er kostenlos?', 'Ja, er ist kostenlos und quelloffen.'],
      ],
    },
  },
  {
    code: 'ja', name: '日本語', og: 'ja_JP',
    ui: {
      skip: '本文へ', home: 'ホーム', docs: 'ドキュメント', guides: 'ガイド', tools: 'ツール', benchmarks: '計測結果', compare: '比較', licenses: 'ライセンス', privacy: 'プライバシー', support: '支援', contact: 'Crater は {uverse} のライブラリです。お問い合わせ:',
      darkMode: 'ダークモード',
      freeTools: '無料ツール', stays: 'ファイルが端末の外に送られることはありません。', canvas: 'モデルの3D表示', noScript: 'このツールには JavaScript が必要です。処理はすべてブラウザ内で行われます。', questions: 'よくある質問', more: 'その他の無料ツール', openEditor: 'エディタを開く', allEnglish: 'すべてのツール（英語）', languages: '言語', library: '同じ処理は、オープンソースの Rust ライブラリ Crater の関数としても使えます。{docs}（英語）', drop: 'ドロップして開く',
      uploaded: ['ファイルはアップロードされますか？', 'いいえ。モデルの読み込みと編集はブラウザ内で行われ、端末の外に送られることはありません。'],
    },
    hub: {
      title: '無料の3Dツール',
      search: 'ブラウザで使える無料3Dツール：STL・3MF・OBJ・GLB',
      description: 'STL、3MF、OBJ、GLB ファイルをブラウザで修復、変換、分割、結合、編集できます。無料、アップロード不要、登録不要。',
      lead: '3Dモデルを開いて、編集して、保存。すべてブラウザ内で動き、ファイルが端末の外に送られることはありません。',
    },
    tools: {
      repair: {
        slug: 'stl-repair', name: '修復',
        tip: '平らな穴をふさぎ、重複した面を取り除き、面を外側に向けます。',
        title: 'STLファイルを修復',
        search: 'STL修復ツール：オンラインで無料、アップロード不要',
        description: '壊れた STL、OBJ、PLY をブラウザで修復。穴をふさぎ、重複した面を削除し、裏返った面を直します。無料、アップロード不要、登録不要。',
        how: { title: 'STLを修復する方法', steps: ['ファイルを開くか、ページにドロップします。', '修復は自動で始まります。直した内容はモデルの下に表示されます。', '「変更前」を押すと、元のモデルと見比べられます。', 'STL や 3MF などの形式を選んで保存します。'] },
        faq: [
          ['どんな問題を直せますか？', '離れた頂点をつなぎ、重複した面を取り除き、平らな穴をふさぎ、裏返った面を外側に向けます。曲面の穴は正しい形が一つに決まらないため、開いたまま残ります。'],
          ['曲面の穴が残ったときは？', '「Make an STL watertight」（英語）を使ってください。3Dスキャンの開いた底面のような、曲面の穴もふさぎます。'],
          ['スライサーで使えますか？', 'スライサーは、すべての辺にちょうど2つの面があり、外側の向きがそろっているかを調べます。この状態が「水密」です。薄すぎる壁は変更されません。'],
        ],
      },
      convert: {
        slug: '3d-converter', name: '変換',
        tip: 'STL、3MF、OBJ、PLY、GLB、FBX、BLEND などを開き、STL、3MF、OBJ、PLY、GLB、glTF、USDZ で保存します。',
        title: '3Dファイル変換',
        search: '3Dファイル変換（無料）：3MF・GLB・FBX・OBJ を STL に',
        description: '3MF から STL、GLB から STL、OBJ から STL、BLEND から STL、STL から OBJ、GLB から USDZ への変換に対応。無料、アップロード不要、登録不要。',
        how: { title: '3Dファイルを変換する方法', steps: ['ファイルを開くか、ページにドロップします。', 'Blender やゲームのモデルを3Dプリントする場合は「m → mm」を選びます。', '新しい形式を選びます：STL、3MF、OBJ、PLY、GLB、glTF、USDZ。', '保存ボタンを押します。'] },
        faq: [
          ['どのファイルを開けますか？', 'STL、3MF、OBJ、PLY、GLB、glTF、FBX、Blender（.blend）、Collada（.dae）、3DS、AMF、OFF、VRML（.wrl）です。ZIP の中のファイルも開けます。保存は STL、3MF、OBJ、PLY、GLB、glTF、USDZ に対応しています。'],
          ['STEP や USDZ は開けますか？', 'いいえ。STEP は CAD の曲面データなので、CAD ソフトが必要です。USDZ は保存できますが、まだ開けません。'],
          ['色やテクスチャは残りますか？', 'いいえ。変換されるのは形とオブジェクト名だけです。色、テクスチャ、ボーン、アニメーションは含まれません。'],
          ['印刷したモデルがとても小さいのはなぜ？', 'GLB、FBX、Blender のファイルは多くの場合メートル単位、スライサーはミリメートル単位です。保存する前に「m → mm」を選んでください。'],
        ],
      },
      split: {
        slug: 'stl-split', name: '分割',
        tip: '平面で切り、閉じた2つのモデルに分けます。',
        title: 'モデルを2つに分割',
        search: 'STL分割ツール：3Dモデルをオンラインで切断、無料',
        description: '3Dモデルを平面で2つに切り、両方の断面をふさいで別々に保存できます。大きなモデルを小さな3Dプリンターで印刷したいときに。無料、アップロード不要。',
        how: { title: 'STLを分割する方法', steps: ['ファイルを開くか、ページにドロップします。', '方向（X、Y、Z）を選び、切る位置を動かします。', '「断面をふさぐ」をオンのままにすると、両方とも閉じたモデルになります。', 'パーツを保存します。STL の場合は、パーツごとのファイルが入った ZIP になります。'] },
        faq: [
          ['分割したモデルは印刷できますか？', 'はい。「断面をふさぐ」がオンなら、水密なモデルから水密な2つのモデルができます。'],
          ['何度も切れますか？', '片方を保存して開き直すか、エディタを使ってください。エディタではすべてのパーツがシーンに残ります。'],
          ['断面が開いたままなのはなぜ？', 'モデルに穴があります。先に修復してから切ってください。'],
        ],
      },
      boolean: {
        slug: 'stl-boolean', name: '結合・差分',
        tip: 'モデルをもう一方で切り抜く、1つに結合する、重なる部分だけを残す。',
        title: '3Dモデルの結合と差分',
        search: 'STL結合ツール：2つの3Dモデルを結合・切り抜き、無料',
        description: '2つの3Dモデルをブラウザで結合して1つの閉じたメッシュに。もう一方の形で切り抜いたり、重なる部分だけを残すこともできます。STL、OBJ、PLY、GLB 対応。',
        how: { title: '2つのSTLを結合する方法', steps: ['1つ目のモデルを開き、続けて2つ目を開きます。', '2つ目のモデルを移動、回転、拡大縮小して位置を合わせます。', '「差分」「結合」「交差」から選びます。', '結果を1つのファイルとして保存します。'] },
        faq: [
          ['なぜ両方のモデルが水密でなければならないのですか？', '切るには、どこが内側かが決まっている必要があります。開いたモデルは先に修復してください。'],
          ['結果は閉じたモデルになりますか？', '自己交差のない閉じたモデル同士なら、結果も閉じたモデルになります。'],
          ['簡単な形で切り抜けますか？', 'はい。2つ目のモデルとして、球、立方体、円柱、円錐、トーラスを選べます。'],
        ],
      },
    },
    editor: {
      slug: 'stl-editor', name: 'エディタ',
      tip: 'すべてのツールを1つの3D画面で使えます。',
      title: 'オンラインSTLエディタ',
      search: '無料のオンラインSTLエディタ：STL・3MF・OBJ・GLBを編集',
      description: 'STL、3MF、OBJ、GLB をオンラインで編集。オブジェクトの移動や切断、頂点と面の編集、修復、ポリゴン削減、中空化、書き出しができます。無料、登録不要。',
      lead: 'オブジェクトの移動、回転、拡大縮小、頂点・辺・面の編集ができ、プロジェクトはブラウザに保存されます。エディタのメニューは英語です。',
      picture: 'モデル、ツール、設定を表示した Crater エディタ',
      how: { title: 'できること', steps: ['STL、3MF、OBJ、PLY、GLB、FBX、BLEND などを開き、複数のオブジェクトを配置する。', 'メッシュの頂点、辺、面を動かす。', 'モデルの修復、ポリゴン削減、平滑化、中空化、分割、結合。', '操作を取り消したり、後日続きから作業したりする。プロジェクトはブラウザに残ります。', 'STL、3MF、OBJ、PLY、GLB、glTF、USDZ で書き出す。'] },
      faq: [
        ['インストールは必要ですか？', 'いいえ。ブラウザで開くだけで使えます。登録も不要です。'],
        ['無料ですか？', 'はい。無料で、オープンソースです。'],
      ],
    },
  },
];

const EDITOR = '/editor/';
const ENGLISH: Record<LocalTool, string> = { repair: '/tools/repair-stl/', convert: '/tools/convert-3d-files/', split: '/tools/split-mesh/', boolean: '/tools/mesh-boolean/' };

/** The same page in every language it has, for the language links and for search. */
export interface Language { lang: string; name: string; path: string }
const group = (english: string, own: (l: Locale) => string): Language[] => [{ lang: 'en', name: 'English', path: english }, ...locales.map((l) => ({ lang: l.code, name: l.name, path: `/${l.code}/${own(l)}` }))];
export const languageGroups: Language[][] = [
  group('/tools/', () => ''),
  group(EDITOR, (l) => `${l.editor.slug}/`),
  ...LOCAL_TOOLS.map((id) => group(ENGLISH[id], (l) => `${l.tools[id].slug}/`)),
];
export const languagesOf = (path: string): Language[] => languageGroups.find((g) => g.some((p) => p.path === path)) ?? [];
