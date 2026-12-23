manifest {
    apiVersion = 2,
    name = "Player Status Telemetry Strip",
    version = "1.1.0",
    author = "hud-craft",
    description = "Samples all eight status readers and paints a gradient footer strip.",
    category = "Telemetry",
    tags = { "status", "overlay", "telemetry" },
    settings = {
        maxSamples = { type = "number", default = 4, min = 1, max = 12, label = "Samples before stop" },
    },
    capabilities = {},
}

local snap = {
    tick = 0,
    inGame = false,
    coord = "?, ?, ?",
    energy = 0,
    runOn = false,
    combat = false,
    anim = false,
    player = "unknown",
}
local minEnergy = 100
local maxEnergy = 0
local samples = 0

return {
    tick = function(api: Api)
        snap.tick = api.status.tick()
        snap.inGame = api.status.inGame()
        local x, z, lvl = api.status.tile()
        snap.coord = if x ~= nil and z ~= nil and lvl ~= nil then string.format("%d,%d,%d", x, z, lvl) else "none"
        snap.energy = api.status.runEnergy()
        snap.runOn = api.status.runEnabled()
        snap.combat = api.status.inCombat()
        snap.anim = api.status.animating()
        snap.player = api.status.name() or "anon"

        minEnergy = math.min(minEnergy, snap.energy)
        maxEnergy = math.max(maxEnergy, snap.energy)
        samples += 1

        if samples >= api.settings.num("maxSamples", 4) then
            api.stop("Telemetry sampled " .. tostring(samples) .. " ticks")
        end
    end,
    onPaint = function(ctx: PaintContext)
        local grad = ctx:createLinearGradient(8, 466, 756, 466)
        grad:addColorStop(0, "rgba(17, 24, 39, 0.92)")
        grad:addColorStop(1, "rgba(30, 58, 138, 0.88)")
        ctx.fillStyle = grad
        ctx:fillRect(8, 466, 748, 28)

        ctx.font = "11px monospace"
        ctx.textBaseline = "middle"
        local items = {
            string.format("User:%s", snap.player),
            string.format("T:%d", snap.tick),
            if snap.inGame then "IN-GAME" else "LOBBY",
            "Tile:" .. snap.coord,
            string.format("Run:%d%%(%s)", snap.energy, if snap.runOn then "ON" else "OFF"),
            if snap.combat then "COMBAT" else "SAFE",
            if snap.anim then "ANIM" else "IDLE",
        }
        local cx = 16
        for _, label in ipairs(items) do
            local ok, m = pcall(function() return ctx:measureText(label) end)
            local w = if ok and m ~= nil then m.width else #label * 7
            ctx.fillStyle = "#f1f5f9"
            ctx:fillText(label, cx, 480)
            cx += w + 16
        end
    end,
    onStop = function(reason: string)
        api.log("Strip stopped:", reason, string.format("energy_range=%d..%d", minEnergy, maxEnergy))
    end,
}
