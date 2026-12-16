'use strict';

const paths = {
  brand: 'M5 17V12L10 9V17M10 12L15 8V17M15 10L19 6V17',
  grid: 'M4 4H10V10H4ZM14 4H20V10H14ZM4 14H10V20H4ZM14 14H20V20H14Z',
  activity: 'M3 8H20M16 4L20 8L16 12M21 16H4M8 12L4 16L8 20',
  chart: 'M4 4V20H21M8 15L12 11L16 13L21 7',
  spark: 'M10 3L12.2 9.8L19 12L12.2 14.2L10 21L7.8 14.2L1 12L7.8 9.8ZM19 3V9M16 6H22',
  layers: 'M12 3L21 8L12 13L3 8ZM3 12L12 17L21 12M3 16L12 21L21 16',
  profile: 'M15.5 8A3.5 3.5 0 1 1 8.5 8A3.5 3.5 0 1 1 15.5 8ZM5 20V18A4 4 0 0 1 9 14H15A4 4 0 0 1 19 18V20',
  'chevron-right': 'M9 5L16 12L9 19',
  'chevron-left': 'M15 5L8 12L15 19',
  'chevron-down': 'M5 9L12 16L19 9',
  calendar: 'M4 6H20V21H4ZM4 10H20M8 3V7M16 3V7',
  download: 'M12 3V15M7 10L12 15L17 10M4 16V21H20V16',
  wallet: 'M19 8V5H5A2 2 0 0 0 3 7V18A2 2 0 0 0 5 20H20V8H5A1.5 1.5 0 0 1 5 5M20 12H15V16H20',
  up: 'M4 16L10 10L14 13L20 6M15 6H20V11',
  down: 'M4 8L10 14L14 11L20 18M15 18H20V13',
  minus: 'M6 12H18',
  percent: 'M5 19L19 5M9 7A2 2 0 1 1 5 7A2 2 0 1 1 9 7ZM19 17A2 2 0 1 1 15 17A2 2 0 1 1 19 17Z',
  receipt: 'M5 3L8 5L12 3L16 5L19 3V21L16 19L12 21L8 19L5 21ZM9 9H15M9 13H15',
  search: 'M16 10A6 6 0 1 1 4 10A6 6 0 1 1 16 10ZM14.5 14.5L20 20',
  filter: 'M3 5H21L14 13V19L10 21V13Z',
  shield: 'M12 3L20 6V11C20 16 16 19 12 21C8 19 4 16 4 11V6ZM8 12L11 15L16 10',
  flag: 'M5 21V4M5 5C10 1 15 8 20 4V14C15 18 10 11 5 15',
  send: 'M3 11L21 3L14 21L11 13ZM11 13L21 3',
};

const routes = {
  overview: ['Overview', 'A clear view of your income, spending, and savings.'],
  activity: ['Activity', 'Browse and filter your historical financial records.'],
  insights: ['Insights', 'Explore financial health, unusual activity, and model forecasts.'],
  assistant: ['Assistant', 'Ask questions grounded in your financial records.'],
};
const currency = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2, minimumFractionDigits: 2 });
const shortCurrency = new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 });
const compact = new Intl.NumberFormat('en-IN', { maximumFractionDigits: 1 });
const dateFormat = new Intl.DateTimeFormat('en-IN', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
const monthFormat = new Intl.DateTimeFormat('en-IN', { month: 'short', timeZone: 'UTC' });
const yearMonthFormat = new Intl.DateTimeFormat('en-IN', { month: 'short', year: 'numeric', timeZone: 'UTC' });
const series = [['income', 'Income', '#7046df'], ['expenses', 'Expenses', '#168b75']];
const categoryColors = ['#7148df', '#a581ed', '#239c87', '#eb996a', '#cbc4db'];
const main = document.querySelector('main');
const announcer = document.querySelector('#announcer');
const state = {
  route: routeFromHash(), period: 'all', data: null, error: '', loading: true,
  search: '', category: '', page: 1, messages: [], pending: false, draft: '',
};
let requestNumber = 0;
let chartObserver;

function routeFromHash() {
  const hash = location.hash.slice(1);
  return Object.hasOwn(routes, hash) ? hash : 'overview';
}

function escapeHTML(value) {
  const characters = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value).replace(/[&<>"']/g, character => characters[character]);
}

function icon(name) {
  return `<canvas data-icon="${name}" aria-hidden="true"></canvas>`;
}

function drawIcons(container = document) {
  container.querySelectorAll('canvas[data-icon]').forEach(canvas => {
    const path = paths[canvas.dataset.icon];
    if (!path) return;
    const scale = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = canvas.height = 24 * scale;
    const ctx = canvas.getContext('2d');
    ctx.scale(scale, scale);
    ctx.strokeStyle = getComputedStyle(canvas).color;
    ctx.lineWidth = canvas.dataset.icon === 'brand' ? 2.45 : 1.65;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.stroke(new Path2D(path));
  });
}

function money(value, precise = false) {
  return value === null ? '—' : (precise ? currency : shortCurrency).format(value);
}

function percent(value) {
  return value === null ? '—' : `${compact.format(value * 100)}%`;
}

function asDate(value) {
  return new Date(value.length === 7 ? `${value}-01T00:00:00Z` : `${value}T00:00:00Z`);
}

function monthOffset(value, offset) {
  const date = asDate(value.slice(0, 7));
  date.setUTCMonth(date.getUTCMonth() + offset);
  return date.toISOString().slice(0, 7);
}

function average(records, key) {
  const values = records.map(row => row[key]).filter(Number.isFinite);
  return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
}

function viewData() {
  const source = state.data.records;
  if (!source.length) return { records: [], previous: [], months: [], start: '', end: '' };
  const end = source[0].date.slice(0, 7);
  const span = Number(state.period);
  const start = span ? monthOffset(end, 1 - span) : source.at(-1).date.slice(0, 7);
  const previousStart = span ? monthOffset(start, -span) : start;
  const records = source.filter(row => row.date.slice(0, 7) >= start);
  const previous = source.filter(row => {
    const month = row.date.slice(0, 7);
    return month >= previousStart && month < start;
  });
  const groups = new Map();
  for (const row of records) {
    const key = row.date.slice(0, 7);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  const months = [];
  for (let key = start; key <= end; key = monthOffset(key, 1)) {
    const group = groups.get(key) || [];
    months.push({ key, income: average(group, 'income'), expenses: average(group, 'expenses'), savings: average(group, 'savings') });
  }
  return { records, previous, months, start, end };
}

function monthlyAverage(records, key) {
  const groups = new Map();
  for (const row of records) {
    const month = row.date.slice(0, 7);
    if (!groups.has(month)) groups.set(month, []);
    groups.get(month).push(row);
  }
  return average([...groups.values()].map(group => ({ [key]: average(group, key) })), key);
}

function dateRange(start, end) {
  if (!start) return 'No records in this period';
  const first = yearMonthFormat.format(asDate(start));
  const last = yearMonthFormat.format(asDate(end));
  return first === last ? first : `${first} – ${last}`;
}

function selectField(id, label, glyph, options, value) {
  return `<label class="select-field">${icon(glyph)}<select id="${id}" aria-label="${label}">${options.map(([key, text]) =>
    `<option value="${escapeHTML(key)}"${key === value ? ' selected' : ''}>${escapeHTML(text)}</option>`).join('')}</select>${icon('chevron-down')}</label>`;
}

function pageHead(controls = '') {
  const [title, description] = routes[state.route];
  return `<div class="page-head"><div><h1>${title}</h1><p>${description}</p></div>${controls ? `<div class="controls">${controls}</div>` : ''}</div>`;
}

function periodControls(exportable = false) {
  return selectField('period', 'Date range', 'calendar', [['3', 'Last 3 months'], ['6', 'Last 6 months'], ['12', 'Last 12 months'], ['all', 'All recorded dates']], state.period)
    + (exportable ? `<button class="button button-primary" type="button" data-action="export">${icon('download')} Export CSV</button>` : '');
}

function delta(current, previous, points = false, lowerIsPositive = false) {
  if (current === null || previous === null || (!points && previous === 0)) return '';
  const change = points ? (current - previous) * 100 : (current - previous) / Math.abs(previous) * 100;
  const display = Number(change.toFixed(1));
  const up = display > 0;
  const neutral = display === 0;
  const status = neutral ? 'neutral' : up === lowerIsPositive ? 'negative' : 'positive';
  return `<span class="delta ${status}">${icon(neutral ? 'minus' : up ? 'up' : 'down')}${up ? '+' : ''}${compact.format(display)}${points ? ' pp' : '%'}</span>`;
}

function metric(title, value, glyph, tint, note, change = '') {
  return `<article class="panel metric"><h2 class="metric-top"><span class="metric-icon ${tint}">${icon(glyph)}</span>${title}</h2><strong class="metric-value">${value}</strong><div class="metric-note">${change}${note}</div></article>`;
}

function trendPanel(view) {
  const legend = series.map(([, name, color]) => `<span class="legend-item"><i class="swatch" style="--swatch:${color}"></i>${name}</span>`).join('');
  const dataRows = view.months.map(row => `<tr><td>${yearMonthFormat.format(asDate(row.key))}</td><td class="number">${money(row.income, true)}</td><td class="number">${money(row.expenses, true)}</td></tr>`).join('');
  return `<section class="panel panel-pad chart-panel"><div class="panel-head"><div><h2>Cash flow</h2><p>Average income and expenses by month</p></div><div class="chart-legend" aria-hidden="true">${legend}</div></div>
    ${view.months.length ? `<div class="chart-wrap"><canvas class="trend-chart" role="img" aria-label="Chart comparing average income and expenses. Monthly values are available in the table below."></canvas><div class="chart-tooltip" hidden aria-hidden="true"></div></div>
    <details class="chart-data"><summary>View monthly values</summary><div class="table-scroll" tabindex="0" role="region" aria-label="Monthly cash flow table"><table><thead><tr><th scope="col">Month</th><th scope="col" class="number">Income</th><th scope="col" class="number">Expenses</th></tr></thead><tbody>${dataRows}</tbody></table></div></details>` : `<p class="empty">No cash flow records in this period.</p>`}</section>`;
}

function categoryPanel(records) {
  const counts = new Map();
  records.forEach(row => {
    if (row.category) counts.set(row.category, (counts.get(row.category) || 0) + 1);
  });
  const ordered = [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const categories = ordered.slice(0, 4);
  const other = ordered.slice(4).reduce((sum, [, count]) => sum + count, 0);
  if (other) categories.push(['Other', other]);
  const total = categories.reduce((sum, [, count]) => sum + count, 0);
  let offset = 0;
  const segments = categories.map(([, count], i) => {
    const from = offset;
    offset += 100 * count / total;
    const gap = categories.length > 1 ? Math.min(.85, (offset - from) / 3) : 0;
    return `${categoryColors[i]} ${from}% ${offset - gap}%, #fff ${offset - gap}% ${offset}%`;
  }).join(',');
  return `<section class="panel panel-pad"><div class="panel-head"><div><h2>Record breakdown</h2><p>Records by spending category</p></div></div>
    ${total ? `<div class="category-layout"><div class="donut" style="background:conic-gradient(${segments})"><div class="donut-center"><strong>${total.toLocaleString('en-IN')}</strong><span>records</span></div></div><ul class="category-list">${categories.map(([name, count], i) =>
      `<li><i class="swatch" aria-hidden="true" style="--swatch:${categoryColors[i]}"></i><span>${escapeHTML(name)}</span><strong>${Math.round(count * 100 / total)}%</strong></li>`).join('')}</ul></div>` : '<p class="empty">No categories in this period.</p>'}
    <a class="text-link" href="#activity">Explore activity ${icon('chevron-right')}</a></section>`;
}

function recordsTable(records, label = 'Financial records') {
  if (!records.length) return '<p class="empty">No matching records.</p>';
  return `<div class="table-scroll" tabindex="0" role="region" aria-label="${label}"><table><thead><tr>
    <th scope="col">Category</th><th scope="col">Date</th><th scope="col">Cash flow</th><th scope="col" class="number">Income</th><th scope="col" class="number">Expenses</th><th scope="col" class="number">Savings</th>
    </tr></thead><tbody>${records.map(row => `<tr><td class="table-category">${escapeHTML(row.category || 'Uncategorized')}</td><td>${dateFormat.format(asDate(row.date))}</td><td>${row.cashFlow ? `<span class="record-tag${row.cashFlow === 'Negative' ? ' negative' : ''}">${escapeHTML(row.cashFlow)}</span>` : '—'}</td><td class="number">${money(row.income, true)}</td><td class="number">${money(row.expenses, true)}</td><td class="number">${money(row.savings, true)}</td></tr>`).join('')}</tbody></table></div>`;
}

function overview(view) {
  function amounts(key, options = {}) {
    const current = monthlyAverage(view.records, key);
    const previous = monthlyAverage(view.previous, key);
    return [current, delta(current, previous, options.points, options.lowerIsPositive)];
  }
  const [savings, savingsChange] = amounts('savings');
  const [income, incomeChange] = amounts('income');
  const [expenses, expensesChange] = amounts('expenses', { lowerIsPositive: true });
  const [rate, rateChange] = amounts('rate', { points: true });
  const comparison = change => change ? 'vs previous period' : 'Selected period';
  return `${pageHead(periodControls(true))}
    <section class="hero" aria-labelledby="hero-title"><div class="hero-copy">
      <h2 id="hero-title" class="hero-label">${icon('wallet')} Average monthly savings</h2>
      <strong class="hero-value">${money(savings, true)}</strong>
      <div class="hero-details">${savingsChange}${savingsChange ? '<span>vs previous period</span>' : ''}<span class="hero-period">${dateRange(view.start, view.end)}</span></div>
      <a class="button hero-link" href="#insights">View insights ${icon('chevron-right')}</a></div>
      <div class="hero-art" aria-hidden="true"><span class="orbit"></span><span class="orbit"></span><span class="orbit"></span><span class="orbit"></span><span class="orbit-dot"></span><span class="orbit-dot"></span><span class="orbit-star">✧</span><span class="coin"></span></div>
    </section>
    <div class="metrics" aria-label="Financial metrics">${metric('Average income', money(income), 'up', 'mint', comparison(incomeChange), incomeChange)}${metric('Average expenses', money(expenses), 'receipt', 'peach', comparison(expensesChange), expensesChange)}${metric('Savings rate', percent(rate), 'percent', '', comparison(rateChange), rateChange)}</div>
    <div class="dashboard-grid">${trendPanel(view)}${categoryPanel(view.records)}</div>
    <section class="panel panel-pad section-panel"><div class="panel-head"><div><h2>Recent records</h2><p>Latest activity in the selected period</p></div><a class="text-link" href="#activity">View all ${icon('chevron-right')}</a></div>${recordsTable(view.records.slice(0, 5), 'Recent records')}</section>`;
}

const pageSize = 12;

function filteredRecords(records) {
  const term = state.search.trim().toLowerCase();
  return records.filter(row => (!state.category || row.category === state.category) && (!term ||
    [row.category, row.date, row.profile, row.cashFlow].some(value => value?.toLowerCase().includes(term))));
}

function activityResults(view) {
  const rows = filteredRecords(view.records);
  const pages = Math.max(1, Math.ceil(rows.length / pageSize));
  state.page = Math.min(state.page, pages);
  const start = (state.page - 1) * pageSize;
  const last = Math.min(start + pageSize, rows.length);
  return `${recordsTable(rows.slice(start, last))}<div class="table-footer"><span>${rows.length ? `${start + 1}–${last} of ${rows.length.toLocaleString('en-IN')} records` : '0 records'}</span>
    <div class="pagination"><button class="icon-button" type="button" data-action="previous" aria-label="Previous page" ${state.page === 1 ? 'disabled' : ''}>${icon('chevron-left')}</button><button class="icon-button" type="button" data-action="next" aria-label="Next page" ${state.page === pages ? 'disabled' : ''}>${icon('chevron-right')}</button></div></div>`;
}

function activity(view) {
  const categories = [...new Set(view.records.map(row => row.category).filter(Boolean))].sort((a, b) => a.localeCompare(b));
  if (!categories.includes(state.category)) state.category = '';
  return `${pageHead(periodControls(true))}<section class="panel panel-pad"><h2>Financial records</h2><p class="panel-description">${dateRange(view.start, view.end)}</p>
    <div class="filter-bar"><label class="search-field">${icon('search')}<input id="record-search" type="search" value="${escapeHTML(state.search)}" placeholder="Search records" aria-label="Search financial records"></label>
    ${selectField('category', 'Spending category', 'filter', [['', 'All categories'], ...categories.map(category => [category, category])], state.category)}</div>
    <div id="activity-results">${activityResults(view)}</div></section>`;
}

function forecastTable(forecasts, label = 'Historical forecast table') {
  const labels = { monthly_income: 'Income', monthly_expense_total: 'Expenses', actual_savings: 'Savings' };
  if (!forecasts.length) return '<p class="empty">Forecast data is unavailable.</p>';
  const dates = [...new Set(forecasts.map(row => row.date))].sort();
  const values = new Map(forecasts.map(row => [`${row.date}/${row.target}`, Number(row.forecasted_value)]));
  return `<div class="table-scroll" tabindex="0" role="region" aria-label="${label}"><table><thead><tr><th scope="col">Forecast month</th>${Object.values(labels).map(label => `<th scope="col" class="number">${label}</th>`).join('')}</tr></thead><tbody>${dates.map(date =>
    `<tr><td>${yearMonthFormat.format(asDate(date))}</td>${Object.keys(labels).map(key => `<td class="number">${money(values.get(`${date}/${key}`) ?? null, true)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function insightRow(label, value) {
  return `<div class="insight-row"><span>${label}</span><strong>${value}</strong></div>`;
}

function personalForecastPanel(forecast) {
  const { forecasts, last_month, months_used, minimum_months } = forecast;
  const description = forecasts.length
    ? `Estimates for the three months after your last recorded month, ${yearMonthFormat.format(asDate(last_month))}. Each estimate uses the average of your ${months_used} recorded months with income, expenses, and savings data.`
    : `A personal forecast needs at least ${minimum_months} months with income, expenses, and savings records. Months available: ${months_used}.`;
  return `<section class="panel panel-pad section-panel forecast-panel"><h2>Your personal forecast</h2><p class="panel-description">${description}</p>${forecasts.length ? forecastTable(forecasts, 'Personal forecast table') : ''}</section>`;
}

function insights(view) {
  const anomalies = state.data.anomalies?.filter(date => date && date.slice(0, 7) >= view.start && date.slice(0, 7) <= view.end).length;
  const credit = average(view.records, 'credit');
  const forecasts = state.data.forecasts;
  return `${pageHead(periodControls())}<div class="metrics insight-metrics">
    ${metric('Avg. credit score', credit === null ? '—' : Math.round(credit), 'shield', '', 'Historical records')}
    ${metric('Debt-to-income', percent(average(view.records, 'debt')), 'percent', 'peach', 'Average in selected period')}
    ${metric('Emergency fund', money(average(view.records, 'reserve')), 'wallet', 'mint', 'Average in selected period')}
    </div><div class="dashboard-grid insight-grid"><section class="panel panel-pad"><h2>Unusual activity</h2><p class="panel-description">Records flagged by the anomaly detection model for review.</p><div class="insight-list">${insightRow('Potential anomalies', anomalies === undefined ? 'Unavailable' : anomalies)}${insightRow('Records in the selected period', view.records.length.toLocaleString('en-IN'))}</div></section>
    <section class="panel panel-pad"><h2>Budget snapshot</h2><p class="panel-description">Average amounts across records in the selected period.</p><div class="insight-list">${insightRow('Budget goal', money(average(view.records, 'budget'), true))}${insightRow('Expenses', money(average(view.records, 'expenses'), true))}</div></section></div>
    ${personalForecastPanel(state.data.personalForecast)}
    <section class="panel panel-pad section-panel forecast-panel"><h2>Historical model forecast</h2><p class="panel-description">Dataset-wide estimates generated from the historical sample. This forecast stays the same across profiles and date filters.</p>${forecastTable(forecasts)}</section>`;
}

const prompts = ['Show my personal forecast', 'How much do I save?', 'What are my monthly expenses?', 'Which category has the most records?'];

function assistantPage() {
  const messages = state.messages;
  const busy = state.pending;
  const context = `Profile ${escapeHTML(state.data.profile)} · Full history`;
  return `${pageHead()}<section class="panel chat-panel" aria-label="Folio Assistant"><header class="chat-head"><span class="metric-icon">${icon('spark')}</span><div><h2>Folio Assistant</h2><p>${context}</p></div></header>
    <div class="chat-body" id="chat-body">${messages.length ? chatLog(messages, busy) : `<div class="chat-welcome"><span class="metric-icon">${icon('spark')}</span><h2>What would you like to find out?</h2><p>Explore your savings, spending, and other recorded financial measures.</p><div class="suggestions">${prompts.map(question => `<button class="button" type="button" data-question="${escapeHTML(question)}">${escapeHTML(question)}</button>`).join('')}</div></div>`}</div>
    <div class="chat-composer"><form id="chat-form"><textarea id="question" rows="1" required maxlength="500" placeholder="Ask about your finances…" aria-label="Your question">${escapeHTML(state.draft)}</textarea><button class="button button-primary" type="submit"${busy ? ' disabled' : ''}>${icon('send')} Send</button></form><p>Answers use your profile’s full history.</p></div></section>`;
}

function chatLog(messages, busy) {
  return `<div class="chat-log" role="log" aria-label="Conversation" tabindex="0">${messages.map(message =>
    `<div class="message ${message.type}"><span class="sr-only">${message.type === 'user' ? 'You' : 'Assistant'}: </span>${escapeHTML(message.text)}${message.sources?.length ? `<ul class="message-sources">${message.sources.map((source, i) =>
      `<li><a href="${escapeHTML(source.url)}" target="_blank" rel="noopener noreferrer">[${i + 1}] ${escapeHTML(source.title)}</a></li>`).join('')}</ul>` : ''}</div>`).join('')}${busy ? '<div class="message assistant" role="status">Looking up your records…</div>' : ''}</div>`;
}

function renderChat() {
  const body = document.querySelector('#chat-body');
  if (!body) return;
  const busy = state.pending;
  body.innerHTML = chatLog(state.messages, busy);
  const log = body.querySelector('.chat-log');
  log.scrollTop = log.scrollHeight;
  document.querySelector('#chat-form button').disabled = busy;
}

function render({ focusPage = false, preserve = '' } = {}) {
  chartObserver?.disconnect();
  const [title] = routes[state.route];
  document.title = `${title} · Folio`;
  document.querySelector('#current-page').textContent = title;
  document.querySelectorAll('[data-route]').forEach(link => {
    if (link.dataset.route === state.route) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  main.setAttribute('aria-busy', String(state.loading));
  if (state.loading) main.innerHTML = `${pageHead()}<div class="panel loading-state" role="status">Loading financial records…</div>`;
  else if (state.error) main.innerHTML = `${pageHead()}<div class="panel empty" role="alert"><p>${escapeHTML(state.error)}</p><button class="button" type="button" data-action="retry">Try again</button></div>`;
  else if (state.route === 'assistant') main.innerHTML = assistantPage();
  else {
    const view = viewData();
    const pages = { overview, activity, insights };
    main.innerHTML = pages[state.route](view);
    if (state.route === 'overview') attachChart(view.months);
  }
  drawIcons();
  if (focusPage) {
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  } else if (preserve) document.getElementById(preserve)?.focus({ preventScroll: true });
  const log = main.querySelector('.chat-log');
  if (log) log.scrollTop = log.scrollHeight;
}

function attachChart(months) {
  const canvas = main.querySelector('.trend-chart');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const tooltip = canvas.nextElementSibling;
  const colors = series.map(([, , color]) => color);
  const amounts = months.flatMap(row => series.map(([key]) => row[key])).filter(Number.isFinite);
  const max = Math.max(0, ...amounts);
  const min = Math.min(0, ...amounts);
  const roughStep = (max - min || 4) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = ([1, 2, 2.5, 5, 10].find(value => value >= roughStep / magnitude) || 10) * magnitude;
  const upper = Math.ceil(max / step) * step || step;
  const lower = Math.floor(min / step) * step;
  let selected = -1;
  let geometry;

  function paint() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);
    const font = getComputedStyle(canvas).fontFamily;
    ctx.font = `12px ${font}`;
    const tickLabel = value => value === 0 ? '₹0' : Math.abs(value) >= 1000 ? `₹${compact.format(value / 1000)}k` : money(value);
    const left = Math.ceil(Math.max(ctx.measureText(tickLabel(upper)).width, ctx.measureText(tickLabel(lower)).width)) + 10;
    const right = width - 12;
    const top = 10;
    const bottom = height - 26;
    const plotWidth = right - left;
    const x = i => months.length === 1 ? left + plotWidth / 2 : left + i * plotWidth / (months.length - 1);
    const y = value => bottom - (value - lower) / (upper - lower) * (bottom - top);
    geometry = { x, width, left, right };
    ctx.lineWidth = 1;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#68647b';
    for (let i = 0, count = Math.round((upper - lower) / step); i <= count; i++) {
      const value = lower + i * step;
      const position = y(value);
      ctx.strokeStyle = '#eeecf4';
      ctx.beginPath();
      ctx.moveTo(left, position);
      ctx.lineTo(right, position);
      ctx.stroke();
      ctx.fillText(tickLabel(value), left - 8, position);
    }
    const interval = Math.max(1, Math.ceil(months.length / Math.max(2, Math.floor(plotWidth / 58))));
    ctx.textBaseline = 'top';
    months.forEach((row, i) => {
      if (i % interval !== 0) return;
      ctx.textAlign = i === 0 ? 'left' : i === months.length - 1 ? 'right' : 'center';
      ctx.fillText(months.length > 12 ? yearMonthFormat.format(asDate(row.key)) : monthFormat.format(asDate(row.key)), x(i), bottom + 9);
    });
    if (selected >= 0) {
      ctx.strokeStyle = '#c5b7e6';
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(x(selected), top); ctx.lineTo(x(selected), bottom); ctx.stroke();
      ctx.setLineDash([]);
    }
    series.forEach(([key], seriesIndex) => {
      const groups = [];
      let group = [];
      months.forEach((row, i) => {
        if (row[key] !== null) group.push([x(i), y(row[key]), i]);
        else if (group.length) { groups.push(group); group = []; }
      });
      if (group.length) groups.push(group);
      groups.forEach(points => {
        function trace() {
          ctx.moveTo(points[0][0], points[0][1]);
          for (let i = 1; i < points.length; i++) {
            const [ax, ay] = points[i - 1];
            const [bx, by] = points[i];
            const middle = (ax + bx) / 2;
            ctx.bezierCurveTo(middle, ay, middle, by, bx, by);
          }
        }
        if (seriesIndex === 0 && points.length > 1) {
          const gradient = ctx.createLinearGradient(0, top, 0, bottom);
          gradient.addColorStop(0, '#a68af054');
          gradient.addColorStop(1, '#f5efff05');
          ctx.beginPath(); trace();
          ctx.lineTo(points.at(-1)[0], bottom); ctx.lineTo(points[0][0], bottom); ctx.closePath();
          ctx.fillStyle = gradient; ctx.fill();
        }
        ctx.strokeStyle = colors[seriesIndex]; ctx.lineWidth = 2.4;
        ctx.beginPath(); trace(); ctx.stroke();
        points.forEach(([px, py, i]) => {
          if (i !== selected && points.length > 1 && months.length > 12) return;
          ctx.beginPath(); ctx.arc(px, py, i === selected ? 4 : 2.7, 0, Math.PI * 2);
          ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.7; ctx.stroke();
        });
      });
    });
  }

  paint();
  chartObserver = new ResizeObserver(() => { tooltip.hidden = true; selected = -1; paint(); });
  chartObserver.observe(canvas);
  canvas.addEventListener('pointermove', event => {
    if (!geometry) return;
    const { x, left, right, width } = geometry;
    const scale = (event.clientX - canvas.getBoundingClientRect().left - left) / (right - left);
    const index = Math.max(0, Math.min(months.length - 1, Math.round(scale * (months.length - 1))));
    if (selected !== index || tooltip.hidden) {
      selected = index;
      paint();
      const row = months[index];
      tooltip.textContent = `${yearMonthFormat.format(asDate(row.key))}\nIncome  ${money(row.income, true)}\nExpenses  ${money(row.expenses, true)}`;
      tooltip.hidden = false;
      tooltip.style.top = '13px';
      tooltip.style.left = `${Math.max(0, Math.min(x(index) + 9, width - tooltip.offsetWidth))}px`;
    }
  });
  canvas.addEventListener('pointerleave', () => { tooltip.hidden = true; selected = -1; paint(); });
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  if (response.status === 401) location.replace(`/login${location.hash}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Something went wrong. Try again.');
  return data;
}

async function loadWorkspace() {
  const ownRequest = ++requestNumber;
  state.loading = true;
  state.error = '';
  render();
  try {
    const data = await fetchJSON('/api/workspace');
    if (ownRequest !== requestNumber) return;
    state.data = data;
    document.querySelector('#profile-name').textContent = `Profile ${data.profile}`;
  } catch (error) {
    if (ownRequest !== requestNumber) return;
    state.error = error instanceof TypeError ? 'Unable to reach the workspace. Check that the local app is running.' : error.message;
  }
  if (ownRequest === requestNumber) {
    state.loading = false;
    render();
  }
}

async function ask(question) {
  const trimmed = question.trim();
  if (!trimmed || state.pending) return;
  const messages = state.messages;
  state.pending = true;
  state.draft = '';
  messages.push({ type: 'user', text: trimmed });
  const input = document.querySelector('#question');
  input.value = '';
  input.focus();
  renderChat();
  try {
    const result = await fetchJSON('/api/assistant', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: trimmed }),
    });
    const sections = [[result.result_type, result.result], [result.explanation_type, result.explanation]];
    const text = sections.filter(([, body]) => body).map(pair => pair.filter(Boolean).join('\n')).join('\n\n');
    messages.push({ type: 'assistant', text, sources: result.sources.filter(source => source.url.startsWith('https://')) });
  } catch (error) {
    messages.push({ type: 'error', text: error instanceof TypeError ? 'Unable to reach the assistant. Try sending your question again.' : error.message });
  } finally {
    state.pending = false;
    renderChat();
    if (state.route === 'assistant') announcer.textContent = messages.at(-1).text;
  }
}

function refreshActivity(focus = '') {
  const results = document.querySelector('#activity-results');
  results.innerHTML = activityResults(viewData());
  drawIcons(results);
  const button = focus && results.querySelector(`[data-action="${focus}"]:not(:disabled)`);
  if (button) button.focus();
  else if (focus) results.querySelector('.pagination button:not(:disabled)')?.focus();
  announcer.textContent = results.querySelector('.table-footer span').textContent;
}

function exportRecords() {
  const view = viewData();
  const records = state.route === 'activity' ? filteredRecords(view.records) : view.records;
  const escapeCell = value => {
    if (value === null) return '';
    if (typeof value === 'number') return String(value);
    const safe = /^[\s]*[=+@\-\t\r]/.test(value) ? `'${value}` : value;
    return `"${safe.replaceAll('"', '""')}"`;
  };
  const columns = [['date', 'Date'], ['profile', 'Profile'], ['category', 'Category'], ['cashFlow', 'Cash flow'], ['income', 'Income (INR)'], ['expenses', 'Expenses (INR)'], ['savings', 'Savings (INR)']];
  const csv = [columns.map(([, label]) => label).join(','), ...records.map(row => columns.map(([key]) => escapeCell(row[key])).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob(['\ufeff', csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = `folio-${state.data.profile}-${view.start || 'records'}.csv`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  announcer.textContent = `Exported ${records.length} records.`;
}

window.addEventListener('hashchange', () => {
  if (location.hash === '#main') return;
  const route = routeFromHash();
  if (state.route !== route) {
    state.route = route;
    render({ focusPage: true });
  }
});

document.querySelector('.skip-link').addEventListener('click', event => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView();
});

const sessionChannel = new BroadcastChannel('folio-session');
sessionChannel.addEventListener('message', () => location.reload());
window.addEventListener('pageshow', event => {
  if (event.persisted) location.reload();
});

document.querySelector('#sign-out').addEventListener('click', async event => {
  const button = event.currentTarget;
  const errorMessage = document.querySelector('#sign-out-error');
  button.disabled = true;
  errorMessage.textContent = '';
  try {
    await fetchJSON('/api/logout', { method: 'POST', headers: { 'Content-Type': 'application/json' } });
    sessionChannel.postMessage('signed-out');
    location.replace('/login');
  } catch {
    errorMessage.textContent = 'Unable to sign out. Try again.';
    button.disabled = false;
  }
});

main.addEventListener('change', event => {
  const { id, value } = event.target;
  if (id === 'period') {
    state.period = value;
    state.page = 1;
    render({ preserve: id });
  } else if (id === 'category') {
    state.category = value;
    state.page = 1;
    refreshActivity();
  }
});

main.addEventListener('input', event => {
  const { id, value } = event.target;
  if (id === 'record-search') {
    state.search = value;
    state.page = 1;
    refreshActivity();
  } else if (id === 'question') state.draft = value;
});

main.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  const { action, question } = button.dataset;
  if (action === 'retry') loadWorkspace();
  else if (action === 'export') exportRecords();
  else if (action === 'next' || action === 'previous') {
    state.page += action === 'next' ? 1 : -1;
    refreshActivity(action);
  } else if (question) ask(question);
});

main.addEventListener('submit', event => {
  if (event.target.id !== 'chat-form') return;
  event.preventDefault();
  ask(document.querySelector('#question').value);
});

loadWorkspace();
