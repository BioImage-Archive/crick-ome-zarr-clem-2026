// Full-resolution field origin in both arrays (the alternate store has T=C=0).
const origin = {x: 2560, y: 3072, z: 482};
const layouts = [
  {id: "bia", name: "S-BIAD4355", depth: 56, side: 378,
    level: "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD4355/87faf390-a7b4-4010-b716-057a89806842/3996bf7c-c174-475d-8504-cd571ea14b2b.ome.zarr/s0"},
  {id: "empiar", name: "EMPIAR-10819-IM1", depth: 64, side: 64,
    level: "https://bioimaging-01-pub.livingobjects.ebi.ac.uk/phase1test/EMPIAR-10819-IM1.zarr/0/0/0"}
];
const crops = {aligned: {width: 64, dy: 0}, shifted: {width: 64, dy: 32}, wide: {width: 512, dy: 0}};
const selector = document.querySelector("#crop");
const image = new Image();

function draw() {
  const {width, dy} = crops[selector.value];
  for (const {id, side, depth} of layouts) {
    const canvas = document.querySelector("#" + id + "-image");
    const ctx = canvas.getContext("2d");
    ctx.drawImage(image, 0, 0);
    let chunks = 0;
    // Draw at global chunk boundaries, including chunks clipped by the field edge.
    for (let y = -(origin.y % side); y < canvas.height; y += side) {
      for (let x = -(origin.x % side); x < canvas.width; x += side) {
        if (x < width && x + side > 0 && y < dy + width && y + side > dy) {
          chunks++;
          ctx.fillStyle = "rgba(33,149,233,0.30)";
          ctx.fillRect(x, y, side, side);
        }
        ctx.strokeStyle = "rgba(12,28,40,0.8)";
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, side, side);
        ctx.strokeStyle = "rgba(255,255,255,0.85)";
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 1, y + 1, side - 2, side - 2);
      }
    }
    ctx.strokeStyle = "#ffd636";
    ctx.lineWidth = 4;
    ctx.strokeRect(2, dy + 2, width - 4, width - 4);
    const mib = chunks * depth * side * side / (1024 ** 2);
    document.querySelector("#" + id + "-count").textContent =
      chunks + (chunks === 1 ? " chunk" : " chunks") + " · " + mib.toFixed(2) + " MiB decoded";
  }
}

image.onload = () => {
  draw();
  selector.addEventListener("change", draw);
};
image.src = "field.png";

document.querySelector("#check").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const output = document.querySelector("#sizes");
  button.disabled = true;
  output.textContent = "Reading object headers…";
  try {
    const sizes = await Promise.all(layouts.map(async ({name, level, depth, side}) => {
      const key = [Math.floor(origin.z / depth), Math.floor(origin.y / side), Math.floor(origin.x / side)].join("/");
      const response = await fetch(level + "/" + key, {method: "HEAD", signal: AbortSignal.timeout(12000)});
      const size = response.headers.get("content-length");
      if (!response.ok || !size) throw new Error("Object size unavailable");
      return name + " · " + Number(size).toLocaleString("en-GB") + " bytes";
    }));
    output.textContent = sizes.join(" / ");
  } catch {
    output.textContent = "The archive headers could not be read. Try again or continue with the decoded sizes above.";
  } finally {
    button.disabled = false;
  }
});
