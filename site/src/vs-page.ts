import './styles/tokens.css';
import './styles/base.css';
import './styles/home.css';
import './styles/vs.css';
import './styles/tools.css';
import { mountCopyButtons, mountLogos } from './lib/common';
import { mountCompactTable } from './lib/compact-table';
import { mountTheme } from './lib/theme';
import './lib/visits';

mountTheme();
mountLogos();
mountCopyButtons();
const table = document.querySelector<HTMLTableElement>('.vs-table');
if (table) mountCompactTable(table);
