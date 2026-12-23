manifest {
    apiVersion = 2,
    name = "Radial Run-Energy and Vital Gauge",
    version = "2.0.0",
    author = "cockpit-ui",
    description = "Draws circular gauges for run energy, HP, and Prayer with full status telemetry.",
    category = "Telemetry",
    tags = { "gauges", "status", "combat", "canvas" },
    settings = {
        lowEnergy = { type = "number", default = 35, min = 5, max = 95, label = "Low energy alert %" },
        stopTick = { type = "number", default = 4, min = 1, max = 12, label = "Auto-stop tick" },
    },
    capabilities = {},
}

local state = {
    tick = 0, inGame = false, x = 0, z = 0, lvl = 0,
    energy = 0, runOn = false, combat = false, anim = false, name = "",
    hp = 1, hpBase = 1, pray = 1, prayBase = 1,
}

local function drawGauge(ctx: PaintContext, cx: number, cy: number, frac: number, title: string, color: string)
    ctx:save()
    local rg = ctx:createRadialGradient(cx, cy, 4, cx, cy, 24)
    rg:addColorStop(0, "rgba(30, 41, 59, 0.95)")
    rg:addColorStop(1, "rgba(15, 23, 42, 0.95)")
    ctx:beginPath()
    ctx:arc(cx, cy, 24, 0, math.pi * 2)
    ctx.fillStyle = rg
    ctx:fill()

    ctx.lineWidth = 4
    ctx.lineJoin = "round"
    ctx.strokeStyle = "#334155"
    ctx:beginPath()
    ctx:arc(cx, cy, 20, -math.pi * 0.5, math.pi * 1.5)
    ctx:stroke()

    ctx.strokeStyle = color
    ctx:beginPath()
    ctx:arc(cx, cy, 20, -math.pi * 0.5, -math.pi * 0.5 + math.pi * 2 * math.clamp(frac, 0, 1))
    ctx:stroke()

    ctx.fillStyle = "#f8fafc"
    ctx.font = "10px sans-serif"
    ctx.textAlign = "center"
    ctx.textBaseline = "middle"
    ctx:fillText(title, cx, cy)
    ctx:restore()
end

return {
    tick = function(api: Api)
        state.tick = api.status.tick()
        state.inGame = api.status.inGame()
        local x, z, l = api.status.tile()
        state.x, state.z, state.lvl = x or 0, z or 0, l or 0
        state.energy = api.status.runEnergy()
        state.runOn = api.status.runEnabled()
        state.combat = api.status.inCombat()
        state.anim = api.status.animating()
        state.name = api.status.name() or "unknown"

        local hp = api.stat("Hitpoints")
        local pr = api.stat("Prayer")
        if hp ~= nil then state.hp, state.hpBase = hp.level, math.max(1, hp.base) end
        if pr ~= nil then state.pray, state.prayBase = pr.level, math.max(1, pr.base) end

        if state.tick >= api.settings.num("stopTick", 4) then
            api.stop("Gauge sample finished at tick " .. tostring(state.tick))
        end
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(9, 13, 24, 0.85)"
        ctx:fillRect(10, 10, 212, 92)
        drawGauge(ctx, 42, 46, state.hp / state.hpBase, "HP", "#ef4444")
        drawGauge(ctx, 104, 46, state.pray / state.prayBase, "PR", "#38bdf8")
        drawGauge(ctx, 166, 46, state.energy / 100, if state.runOn then "RUN" else "WLK", "#facc15")

        local alert = state.combat or state.energy < api.settings.num("lowEnergy", 35)
        ctx.fillStyle = if alert then "#fca5a5" else "#94a3b8"
        ctx.font = "10px monospace"
        ctx:fillText(
            string.format("%s (%d,%d,%d) %s", state.name, state.x, state.z, state.lvl, if state.anim then "ACT" else "IDL"),
            16, 92
        )
    end,
    onStop = function(reason: string)
        api.log("Gauge HUD stopped:", reason, "inGame=" .. tostring(state.inGame))
    end,
}
