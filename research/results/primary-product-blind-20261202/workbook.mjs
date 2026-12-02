// Build two offline Excel forms from the verified, metadata-free PNGs.
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
const require = createRequire(import.meta.url);
const { Workbook, SpreadsheetFile } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);

const [work, output] = process.argv.slice(2);
const images = JSON.parse(await fs.readFile(path.join(work, "images.json"), "utf8"));
const labels = ["上衣", "裤装", "鞋", "耳环", "项链", "戒指", "眼镜", "其他商品", "无法唯一确定", "无可辨商品"];
await fs.mkdir(output, { recursive: true });
for (const role of ["A", "B"]) {
  const dest = path.join(output, role + ".xlsx");
  try { await fs.access(dest); throw Error("Existing workbook: " + dest); }
  catch (err) { if (err.code !== "ENOENT") throw err; }
}
for (const role of ["A", "B"]) {
  const book = Workbook.create();
  const sheet = book.worksheets.add("逐图标注");
  const end = 9 + images.length;
  sheet.showGridLines = false;
  sheet.getRange("A:A").format.columnWidth = 2;
  for (const [col, width] of Object.entries({B:68,C:366,D:140,E:240,F:180})) {
    sheet.getRange(col + ":" + col).format.columnWidthPx = width;
  }
  const content = sheet.getRange("B2:F" + end);
  content.format.font = {name:"Microsoft YaHei", size:10, color:"#253947"};
  content.format.verticalAlignment = "center";
  const lines = [
    "照片中的主商品类别　·　独立标注 " + role,
    "逐图标注",
    "独立看整张照片。如果照片在展示一类商品，先在 D 列选择你认为的主类别；可放大查看。",
    "有多个合理主类或主类难以辨认，选「无法唯一确定」；主商品属于七类以外，选「其他商品」；没有可辨认的商品，选「无可辨商品」。",
    "再在 E 列填其他清楚可见的商品类别，多类用顿号隔开，无则填「无」，看不清填「看不清」。主类不明时填全部可辨类别。同类多件只记一次。",
    "类别用词：上衣（含外套）、裤装（含短裤）、鞋、耳环、项链、戒指、眼镜（含太阳镜）、其他商品。其他商品的具体名称可写在 F 列。",
    "请按编号逐行完成，E 列也需填写，F 列自愿。只根据图片独立作答，保存并交回本文件。"
  ];
  lines.forEach((line,i) => {
    const row = i + 2;
    sheet.mergeCells("B"+row+":F"+row);
    sheet.getRange("B"+row).values = [[line]];
    sheet.getRange("B"+row+":F"+row).format.rowHeight = row === 2 ? 25 : (row === 3 ? 14 : 21);
  });
  const title = sheet.getRange("B2:F2");
  title.format.font = {name:"Microsoft YaHei",size:14,bold:true,color:"#234B57"};
  title.format.borders = {bottom:{style:"thin",color:"#95AAAC"}};
  sheet.getRange("B9:F9").values = [["编号","整张照片","主商品（选一项）","其他可见类别（必填）","判断依据（选填）"]];
  const header = sheet.getRange("B9:F9");
  header.format.fill = "#254B57";
  header.format.font = {name:"Microsoft YaHei",size:10,bold:true,color:"#FFFFFF"};
  header.format.rowHeight = 20;
  const fields = sheet.getRange("D10:F"+end);
  fields.format.fill = "#EEF6F5";
  fields.format.wrapText = true;
  fields.format.font = {name:"Microsoft YaHei",size:10,color:"#215969"};
  sheet.getRange("D10:D"+end).dataValidation = {rule:{type:"list",values:labels}};
  sheet.freezePanes.freezeRows(9);
  const sorted = [...images].sort((a,b) => a[role].localeCompare(b[role]));
  for (const [i, img] of sorted.entries()) {
    const row = 10+i;
    const scale = Math.min(354/img.width, 264/img.height, 1);
    const heightPx = Math.round(img.height*scale), widthPx = Math.round(img.width*scale);
    sheet.getRange("B"+row).values = [[img[role]]];
    sheet.getRange("B"+row+":F"+row).format.rowHeightPx = heightPx+12;
    const png = await fs.readFile(path.join(work,img.file));
    sheet.images.add({dataUrl:"data:image/png;base64,"+png.toString("base64"),
      anchor:{from:{row:row-1,col:2},extent:{widthPx,heightPx}}});
  }
  const xlsx = await SpreadsheetFile.exportXlsx(book);
  await xlsx.save(path.join(output,role+".xlsx"));
  const preview = await book.render({sheetName:"逐图标注",range:"A1:F10",scale:1,format:"png"});
  await fs.writeFile(path.join(work,"preview-"+role+".png"),new Uint8Array(await preview.arrayBuffer()));
}
