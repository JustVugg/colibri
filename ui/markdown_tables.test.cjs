const fs = require("fs");
const html = fs.readFileSync("index.html", "utf8");
const start = html.indexOf("/* ================================================= markdown");
const end = html.indexOf("function mdSegs", start);
if (start < 0 || end < 0) throw new Error("markdown functions not found");
const src = html.slice(start, end);

const harness = `
const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const mathCut = (t) => ({ s: t, list: [] });
const citeify = (s) => s;
const tr = (s) => s;
const mathPut = (h) => h;
${src}
const table = "| Flag | Description |\\n| --- | --- |\\n| --verbose | Print more |\\n| --temp | Temperature |";
const out = mdBlock(table);
if (!out.includes("<td>--verbose</td>") || !out.includes("<td>--temp</td>")) {
  throw new Error("data rows starting with -- were dropped: " + out);
}
let sepOnly;
try {
  sepOnly = mdBlock("| --- | --- |");
} catch (e) {
  throw new Error("separator-only table threw: " + e.message);
}
if (sepOnly.includes("<table")) throw new Error("separator-only table rendered a table: " + sepOnly);
const normal = mdBlock("| A | B |\\n| :--- | ---: |\\n| 1 | 2 |");
if (!normal.includes("<th>A</th>") || !normal.includes("<td>2</td>")) throw new Error("normal table broken: " + normal);
console.log("markdown table ok");
`;
new Function(harness)();