import type { ReactNode } from "react";

/*
  Minimal markdown renderer for copilot answers. It builds React elements only (never
  innerHTML), so model output cannot inject markup. Supports headings, lists, tables,
  paragraphs, **bold**, _italic_ / *italic* and `code`.
*/

const INLINE = /(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_|\*[^*]+\*)/g;

function renderInline(text: string): ReactNode[] {
  return text.split(INLINE).map((part, index) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={index} className="font-semibold text-ink">{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={index} className="rounded bg-raised px-1 py-px text-[12px]">{part.slice(1, -1)}</code>;
    }
    if ((part.startsWith("_") && part.endsWith("_")) || (part.startsWith("*") && part.endsWith("*"))) {
      if (part.length > 2) return <em key={index}>{part.slice(1, -1)}</em>;
    }
    return part;
  });
}

function splitRow(line: string): string[] {
  return line.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
}

export function Markdown({ text }: { text: string }) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];

    if (line.trim().startsWith("|")) {
      const tableLines: string[] = [];
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        tableLines.push(lines[index]);
        index += 1;
      }
      const [header, , ...rows] = tableLines;
      blocks.push(
        <div key={`t${index}`} className="overflow-x-auto">
          <table>
            <thead>
              <tr>{splitRow(header).map((cell, i) => <th key={i}>{renderInline(cell)}</th>)}</tr>
            </thead>
            <tbody>
              {rows.map((row, r) => (
                <tr key={r}>{splitRow(row).map((cell, i) => <td key={i} className="readout">{renderInline(cell)}</td>)}</tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      continue;
    }

    if (/^\s*[-*] /.test(line)) {
      const items: string[] = [];
      while (index < lines.length && /^\s*[-*] /.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*] /, ""));
        index += 1;
      }
      blocks.push(
        <ul key={`l${index}`} className="my-1 list-disc space-y-1 pl-5">
          {items.map((item, i) => <li key={i}>{renderInline(item)}</li>)}
        </ul>,
      );
      continue;
    }

    const heading = /^(#{1,4})\s+(.*)$/.exec(line);
    if (heading) {
      blocks.push(<h4 key={`h${index}`} className="mt-1 text-[14px] font-semibold text-ink">{renderInline(heading[2])}</h4>);
    } else if (line.trim()) {
      blocks.push(<p key={`p${index}`}>{renderInline(line)}</p>);
    }
    index += 1;
  }

  return <div className="markdown flex flex-col gap-1.5 text-[13.5px] leading-relaxed text-ink/90">{blocks}</div>;
}
