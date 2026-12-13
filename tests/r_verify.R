#!/usr/bin/env Rscript
# Independent verification of the graph-theoretical NMA core.
#
# 1. A base-R implementation (no packages) recomputes the multi-arm
#    Moore-Penrose adjustment, the Laplacian WLS estimates, tau^2, the
#    Q decomposition and P-scores.
# 2. If netmeta is installed, the same quantities are compared against
#    netmeta and the script fails unless every absolute difference is
#    <= 1e-8.
# 3. A JSON reference file is written for the Python unit tests.
#
# Usage:
#   Rscript tests/r_verify.R [input.csv] [output.json]
# Defaults:
#   data/network_nma_synthetic.csv -> tests/r_reference_nma.json

args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[1] else "data/network_nma_synthetic.csv"
output <- if (length(args) >= 2) args[2] else "tests/r_reference_nma.json"

if (!file.exists(input)) stop("Run from the repository root; missing ", input)

dat <- read.csv(input, comment.char = "#", stringsAsFactors = FALSE,
                fileEncoding = "UTF-8-BOM")
names(dat) <- tolower(trimws(names(dat)))
if ("studlab" %in% names(dat)) names(dat)[names(dat) == "studlab"] <- "study"
if ("event" %in% names(dat)) names(dat)[names(dat) == "event"] <- "events"
if (!"study" %in% names(dat)) stop("input needs a studlab/study column")
dat$study <- trimws(dat$study)

is_contrast <- all(c("treat1", "treat2", "effect", "se") %in% names(dat)) ||
  all(c("treat1", "treat2", "te", "sete") %in% names(dat))
is_arm <- all(c("treat", "events", "n") %in% names(dat))
is_wide <- all(c("treat1", "treat2", "event1", "n1", "event2", "n2") %in% names(dat))
if (is_contrast && !"effect" %in% names(dat)) {
  dat$effect <- dat$te
  dat$se <- dat$sete
}
if (!is_contrast && !is_arm && !is_wide) {
  stop("unsupported layout for R verification; use arm-level binary or contrast data")
}
if (is_wide) stop("wide binary input is verified through the long arm-level file")

# ---------------------------------------------------------------------------
# Small dense linear algebra
# ---------------------------------------------------------------------------
pinv <- function(A, tol = 1e-10) {
  s <- svd(A)
  dmax <- max(s$d)
  dinv <- ifelse(s$d > tol * dmax, 1 / s$d, 0)
  s$v %*% (dinv * t(s$u))
}

incidence <- function(k) {
  m <- k * (k - 1) / 2
  B <- matrix(0, nrow = m, ncol = k)
  idx <- 1
  for (i in seq_len(k - 1)) {
    for (j in (i + 1):k) {
      B[idx, i] <- 1
      B[idx, j] <- -1
      idx <- idx + 1
    }
  }
  B
}

multiarm_adj <- function(v, k, tol = 1e-10) {
  m <- length(v)
  if (k <= 2 || m <= 1) return(v)
  B <- incidence(k)
  weighted <- t(B) %*% diag(v, nrow = m) %*% B
  R <- diag(diag(weighted)) - weighted
  Lt <- -0.5 * t(B) %*% B %*% R %*% t(B) %*% B / k^2
  L <- pinv(Lt, tol = tol)
  W <- diag(diag(L)) - L
  idx <- 1
  out <- numeric(m)
  for (i in seq_len(k - 1)) {
    for (j in (i + 1):k) {
      out[idx] <- 1 / W[i, j]
      idx <- idx + 1
    }
  }
  out
}

# ---------------------------------------------------------------------------
# Study blocks (log OR, 0.5 correction for a zero cell)
# ---------------------------------------------------------------------------
blocks <- list()
for (s in sort(unique(dat$study))) {
  sub <- dat[dat$study == s, , drop = FALSE]
  if (is_contrast) {
    arms <- sort(unique(c(sub$treat1, sub$treat2)))
    k <- length(arms)
    m <- k * (k - 1) / 2
    if (nrow(sub) != m) stop("Study ", s, " must list all ", m, " pairwise comparisons")
    y <- numeric(m); v <- numeric(m); idx <- 1
    for (i in seq_len(k - 1)) {
      for (j in (i + 1):k) {
        a <- arms[i]; b <- arms[j]
        row <- which((sub$treat1 == a & sub$treat2 == b) | (sub$treat1 == b & sub$treat2 == a))
        if (length(row) != 1) stop("Study ", s, ": missing or duplicate ", a, "-", b)
        sign <- if (sub$treat1[row] == a) 1 else -1
        y[idx] <- sign * sub$effect[row]
        v[idx] <- sub$se[row]^2
        idx <- idx + 1
      }
    }
  } else {
    arms <- sort(unique(sub$treat))
    k <- length(arms)
    ev <- setNames(sub$events, sub$treat)
    nn <- setNames(sub$n, sub$treat)
    zero <- any(ev <= 0 | ev >= nn)
    if (zero) {
      a <- ev + 0.5
      N <- nn + 1
    } else {
      a <- ev
      N <- nn
    }
    logit <- log(a / (N - a))
    var <- 1 / a + 1 / (N - a)
    m <- k * (k - 1) / 2
    y <- numeric(m); v <- numeric(m); idx <- 1
    for (i in seq_len(k - 1)) {
      for (j in (i + 1):k) {
        y[idx] <- logit[arms[i]] - logit[arms[j]]
        v[idx] <- var[arms[i]] + var[arms[j]]
        idx <- idx + 1
      }
    }
  }
  blocks[[s]] <- list(study = s, arms = arms, k = k, y = y, v = v)
}

treatments <- sort(unique(unlist(lapply(blocks, `[[`, "arms"))))
K <- length(treatments)
studies <- names(blocks)
reference <- if ("Placebo" %in% treatments) "Placebo" else treatments[1]
treatments <- c(reference, setdiff(treatments, reference))

rows <- unlist(lapply(blocks, function(b) length(b$y)))
X <- matrix(0, nrow = sum(rows), ncol = K)
colnames(X) <- treatments
y <- numeric(sum(rows))
study_vec <- character(sum(rows))
v_raw <- numeric(sum(rows))
offset <- 0
for (s in studies) {
  b <- blocks[[s]]
  for (r in seq_along(b$y)) {
    i <- offset + r
    y[i] <- b$y[r]
    study_vec[i] <- s
    v_raw[i] <- b$v[r]
  }
  idx <- 1
  for (p in seq_len(b$k - 1)) {
    for (q in (p + 1):b$k) {
      i <- offset + idx
      X[i, b$arms[p]] <- 1
      X[i, b$arms[q]] <- -1
      idx <- idx + 1
    }
  }
  offset <- offset + length(b$y)
}

adjust_all <- function(extra = 0) {
  out <- numeric(length(v_raw))
  offset <- 0
  for (s in studies) {
    b <- blocks[[s]]
    n <- length(b$y)
    out[(offset + 1):(offset + n)] <- multiarm_adj(b$v + extra, b$k)
    offset <- offset + n
  }
  out
}

wls <- function(v) {
  w <- 1 / v
  L <- t(X) %*% (w * X)
  Lp <- pinv(L)
  b <- t(X) %*% (w * y)
  theta <- as.vector(Lp %*% b)
  names(theta) <- treatments
  Q <- sum(w * (y - as.vector(X %*% theta))^2)
  list(theta = theta, Lp = Lp, Q = Q, w = w)
}

v_fe <- adjust_all(0)
fe <- wls(v_fe)
df_total <- sum(unlist(lapply(blocks, function(b) b$k - 1))) - (K - 1)

W <- diag(fe$w)
H <- X %*% fe$Lp %*% t(X) %*% W
E <- outer(study_vec, study_vec, "==")
Omega <- (X %*% t(X)) * E / 2
denom <- sum(diag((diag(length(y)) - H) %*% Omega %*% W))
tau2 <- max(0, (fe$Q - df_total) / denom)

v_re <- adjust_all(tau2)
re <- wls(v_re)

# The Laplacian is singular; centre both solutions on the reference treatment
# so the reported effects are directly comparable to netmeta.
fe$theta <- fe$theta - fe$theta[reference]
re$theta <- re$theta - re$theta[reference]

design <- vapply(blocks, function(b) paste(sort(b$arms), collapse = "+"), "")
Q_within <- 0
df_within <- 0
for (d in unique(design)) {
  rows_d <- which(design[study_vec] == d)
  Xd <- X[rows_d, , drop = FALSE]
  wd <- fe$w[rows_d]
  Ld <- t(Xd) %*% (wd * Xd)
  thd <- as.vector(pinv(Ld) %*% (t(Xd) %*% (wd * y[rows_d])))
  resid <- y[rows_d] - as.vector(Xd %*% thd)
  Q_within <- Q_within + sum(wd * resid^2)
  ks <- sum(vapply(blocks[design == d], function(b) b$k - 1, 0))
  df_within <- df_within + ks - (length(strsplit(d, "+", fixed = TRUE)[[1]]) - 1)
}
Q_between <- fe$Q - Q_within
df_between <- df_total - df_within

pscores <- function(theta, Lp) {
  out <- numeric(K)
  for (i in seq_len(K)) {
    acc <- 0
    for (j in setdiff(seq_len(K), i)) {
      se <- sqrt(Lp[i, i] + Lp[j, j] - 2 * Lp[i, j])
      acc <- acc + pnorm((theta[j] - theta[i]) / se)
    }
    out[i] <- acc / (K - 1)
  }
  names(out) <- treatments
  out
}
P_fe <- pscores(fe$theta, fe$Lp)
P_re <- pscores(re$theta, re$Lp)

# ---------------------------------------------------------------------------
# Node splitting (SIDE back-calculation)
# ---------------------------------------------------------------------------
pair_effects <- function(a, b) {
  effects <- numeric(0); variances <- numeric(0)
  for (s in studies) {
    blk <- blocks[[s]]
    idx <- 0
    for (i in seq_len(blk$k - 1)) {
      for (j in (i + 1):blk$k) {
        idx <- idx + 1
        if ((blk$arms[i] == a && blk$arms[j] == b) || (blk$arms[i] == b && blk$arms[j] == a)) {
          effects <- c(effects, if (blk$arms[i] == a) blk$y[idx] else -blk$y[idx])
          variances <- c(variances, blk$v[idx])
        }
      }
    }
  }
  list(effect = effects, variance = variances)
}

direct_est <- function(a, b, tau = 0) {
  d <- pair_effects(a, b)
  w <- 1 / (d$variance + tau)
  c(sum(w * d$effect) / sum(w), sqrt(1 / sum(w)))
}

direct_tau <- function(a, b) {
  d <- pair_effects(a, b)
  if (length(d$effect) < 2) return(0)
  w <- 1 / d$variance
  pooled <- sum(w * d$effect) / sum(w)
  Q <- sum(w * (d$effect - pooled)^2)
  den <- sum(w) - sum(w^2) / sum(w)
  max(0, (Q - (length(d$effect) - 1)) / den)
}

node_rows <- function(theta, Lp, model) {
  out <- list()
  for (a in treatments) {
    for (b in treatments) {
      if (a >= b) next
      d <- pair_effects(a, b)
      if (length(d$effect) == 0) next
      tau_d <- if (model == "re") direct_tau(a, b) else 0
      de <- direct_est(a, b, tau_d)
      ia <- match(a, treatments); ib <- match(b, treatments)
      se_net <- sqrt(Lp[ia, ia] + Lp[ib, ib] - 2 * Lp[ia, ib])
      prop <- se_net^2 / de[2]^2
      if (!is.finite(prop) || prop <= 1e-10 || prop >= 1 - 1e-10) next
      overall <- theta[ia] - theta[ib]
      indirect <- (overall - prop * de[1]) / (1 - prop)
      se_ind <- se_net / sqrt(1 - prop)
      diff <- de[1] - indirect
      se_diff <- sqrt(de[2]^2 + se_ind^2)
      z <- diff / se_diff
      out[[length(out) + 1]] <- list(
        treat1 = a, treat2 = b, studies = length(d$effect),
        direct = de[1], se_direct = de[2],
        indirect = indirect, se_indirect = se_ind,
        diff = diff, se_diff = se_diff,
        z = z, p = 2 * pnorm(-abs(z))
      )
    }
  }
  out
}
ns_fe <- node_rows(fe$theta, fe$Lp, "fe")
ns_re <- node_rows(re$theta, re$Lp, "re")

# ---------------------------------------------------------------------------
# netmeta comparison (optional, only for arm-level binary data)
# ---------------------------------------------------------------------------
netmeta_version <- NULL
max_diff <- NA_real_
if (!is_contrast && requireNamespace("netmeta", quietly = TRUE)) {
  suppressMessages(library(netmeta))
  netmeta_version <- as.character(packageVersion("netmeta"))
  pw <- pairwise(treat = treat, event = events, n = n, studlab = study,
                 data = dat, sm = "OR")
  m <- netmeta(TE, seTE, treat1, treat2, studlab, data = pw, sm = "OR",
               common = FALSE, random = TRUE, reference = reference)
  nr <- netrank(m, small.values = "good")
  diffs <- c(
    tau2 = abs(m$tau^2 - tau2),
    Q = abs(m$Q - fe$Q),
    Q_within = abs(m$Q.heterogeneity - Q_within),
    Q_between = abs(m$Q.inconsistency - Q_between),
    theta_re = max(abs(m$TE.random[treatments, reference] - re$theta[treatments])),
    theta_fe = max(abs(m$TE.fixed[treatments, reference] - fe$theta[treatments])),
    pscore_re = max(abs(nr$Pscore.random[treatments] - P_re[treatments])),
    pscore_fe = max(abs(nr$Pscore.fixed[treatments] - P_fe[treatments]))
  )
  max_diff <- max(diffs)
  cat("netmeta ", netmeta_version, " maximum absolute difference: ",
      sprintf("%.3e", max_diff), "\n", sep = "")
  if (max_diff > 1e-8) {
    print(diffs)
    stop("netmeta cross-check exceeded 1e-8")
  }
}

# ---------------------------------------------------------------------------
# Minimal JSON writer (base R only)
# ---------------------------------------------------------------------------
json_escape <- function(s) {
  s <- gsub("\\\\", "\\\\\\\\", s)
  s <- gsub('"', '\\\\"', s)
  s
}

to_json <- function(x, indent = 0) {
  pad <- strrep(" ", indent)
  if (is.null(x)) return("null")
  if (is.matrix(x)) {
    return(to_json(lapply(seq_len(nrow(x)), function(i) as.numeric(x[i, ])), indent))
  }
  if (is.list(x)) {
    if (is.null(names(x)) || any(names(x) == "")) {
      vals <- vapply(x, to_json, "", indent + 2)
      if (length(vals) == 0) return("[]")
      return(paste0("[\n", paste0(pad, "  ", vals, collapse = ",\n"), "\n", pad, "]"))
    }
    vals <- character(length(x))
    for (i in seq_along(x)) {
      vals[i] <- paste0(pad, "  ", '"', json_escape(names(x)[i]), '": ', to_json(x[[i]], indent + 2))
    }
    return(paste0("{\n", paste(vals, collapse = ",\n"), "\n", pad, "}"))
  }
  if (!is.null(names(x)) && length(x) > 1) return(to_json(as.list(x), indent))
  if (length(x) > 1) {
    vals <- vapply(x, to_json, "", indent)
    return(paste0("[", paste(vals, collapse = ", "), "]"))
  }
  if (is.character(x)) return(paste0('"', json_escape(x), '"'))
  if (is.logical(x)) return(ifelse(x, "true", "false"))
  if (is.numeric(x)) {
    if (!is.finite(x)) return("null")
    return(sprintf("%.17g", x))
  }
  "null"
}

se_matrix <- function(Lp) {
  out <- matrix(0, K, K, dimnames = list(treatments, treatments))
  for (i in seq_len(K)) for (j in seq_len(K)) {
    out[i, j] <- sqrt(max(0, Lp[i, i] + Lp[j, j] - 2 * Lp[i, j]))
  }
  out
}

payload <- list(
  schema = "clinical-nma/r-reference/v1",
  r_version = R.version.string,
  netmeta_version = netmeta_version,
  netmeta_max_abs_diff = max_diff,
  input = basename(input),
  synthetic_demo_only = TRUE,
  treatments = treatments,
  K = K,
  tau2 = tau2,
  Q = fe$Q,
  df_Q = df_total,
  Q_within = Q_within,
  df_within = df_within,
  Q_between = Q_between,
  df_between = df_between,
  theta_fe = fe$theta,
  theta_re = re$theta,
  se_fe = se_matrix(fe$Lp),
  se_re = se_matrix(re$Lp),
  pscore_fe = P_fe,
  pscore_re = P_re,
  nodesplit_fe = ns_fe,
  nodesplit_re = ns_re
)

dir.create(dirname(output), showWarnings = FALSE, recursive = TRUE)
writeLines(to_json(payload), output, useBytes = TRUE)

cat("R ", as.character(getRversion()), " verification complete\n", sep = "")
cat(sprintf("tau2 = %.12f   Q = %.12f   Q_within = %.12f   Q_between = %.12f\n",
            tau2, fe$Q, Q_within, Q_between))
cat(sprintf("P-scores (random): %s\n",
            paste(sprintf("%s=%.6f", names(P_re), P_re), collapse = "  ")))
cat("Written to ", output, "\n", sep = "")
