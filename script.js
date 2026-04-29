let modelo;
let grafico = null;
let modeloEntrenado = false;

const btnEntrenar = document.getElementById("btnEntrenar");
const btnPredecir = document.getElementById("btnPredecir");
const estado = document.getElementById("estado");
const listaResultados = document.getElementById("listaResultados");
const resumenLoss = document.getElementById("resumenLoss");

btnEntrenar.addEventListener("click", entrenarModelo);
btnPredecir.addEventListener("click", predecirValores);

async function entrenarModelo() {
  estado.textContent = "Estado: Entrenando modelo...";
  listaResultados.innerHTML = "";
  resumenLoss.textContent = "";

  modelo = tf.sequential();

  modelo.add(
    tf.layers.dense({
      units: 1,
      inputShape: [1],
    }),
  );

  modelo.compile({
    optimizer: tf.train.sgd(0.01),
    loss: "meanSquaredError",
  });

  const xs = tf.tensor2d([1, 2, 3, 4, 5], [5, 1]);
  const ys = tf.tensor2d([8, 10, 12, 14, 16], [5, 1]);

  const historialLoss = [];

  await modelo.fit(xs, ys, {
    epochs: 100,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        historialLoss.push(logs.loss);
        console.log(`Época ${epoch + 1}: loss = ${logs.loss}`);
      },
    },
  });

  modeloEntrenado = true;
  estado.textContent = "Estado: Modelo entrenado correctamente";

  graficarPerdida(historialLoss);
}

function graficarPerdida(losses) {
  const ctx = document.getElementById("graficaPerdida").getContext("2d");

  if (grafico !== null) {
    grafico.destroy();
  }

  grafico = new Chart(ctx, {
    type: "line",
    data: {
      labels: losses.map((_, i) => i + 1),
      datasets: [
        {
          label: "Pérdida (Loss)",
          data: losses,
          borderWidth: 2,
          tension: 0.3,
        },
      ],
    },
    options: {
      scales: {
        x: {
          title: {
            display: true,
            text: "Época",
          },
        },
        y: {
          title: {
            display: true,
            text: "Valor de pérdida",
          },
        },
      },
    },
  });

  const inicial = losses[0];
  const final = losses[losses.length - 1];
  const reduccion = ((inicial - final) / inicial) * 100;

  resumenLoss.textContent = `Pérdida inicial: ${inicial.toFixed(4)}, Pérdida final: ${final.toFixed(4)} (Reducción: ${reduccion.toFixed(2)}%)`;
}

function predecirValores() {
  if (!modeloEntrenado) {
    estado.textContent = "Estado: Primero tenés que entrenar el modelo";
    return;
  }

  listaResultados.innerHTML = "";

  const entrada = document.getElementById("valoresX").value;

  const valores = entrada
    .split(",")
    .map((valor) => Number(valor.trim()))
    .filter((valor) => !isNaN(valor));

  valores.forEach((x) => {
    const tensor = tf.tensor2d([x], [1, 1]);
    const prediccion = modelo.predict(tensor);
    const resultado = prediccion.dataSync()[0];

    const item = document.createElement("li");
    item.textContent = `Para x = ${x}: y = ${resultado.toFixed(2)}`;
    listaResultados.appendChild(item);
  });
}
