manifest {
    apiVersion = 2,
    name = "Seers Maple Tick Chopper",
    version = "1.0",
    author = "TimberLab",
    description = "Power-chop Seers maples with Knife tick manipulation and live HUD.",
    category = "Gathering",
    tags = { "woodcutting", "maple", "power" },
    settings = {
        radius = { type = "number", default = 18, min = 6, max = 40, label = "Tree search radius" },
        knifeTick = { type = "boolean", default = true, label = "Knife tick manipulation" },
    },
    capabilities = {},
}

local sessionYield = 0
local sessionXp = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local res = api.gather.run({
            skill = "Woodcutting",
            woodcuttingResources = { "maple" },
            targetPreference = "Nearest",
            tickMethod = if api.settings.bool("knifeTick", true) then "Knife" else "Off",
            location = "Site",
            site = "woodcutting.seers.maples",
            radius = api.settings.num("radius", 18),
            disposition = "Power",
            buyTools = false,
            reserveTeleport = "Off",
            reserveCasts = 0,
            allowTeleports = false,
            allowWilderness = false,
            allowDangerZones = false,
            deathPolicy = "Recover",
            maxDeaths = 2,
        })
        if res.kind == "done" and res.value ~= nil and res.value.counts ~= nil then
            sessionYield += res.value.counts.yielded
            sessionXp += res.value.counts.xp
        end
        api.stop("Maple session finished")
    end,
    onPaint = function(ctx: PaintContext)
        local wc = api.stat("woodcutting")
        local lvl = if wc ~= nil then wc.level else 0
        ctx.fillStyle = "rgba(15, 28, 18, 0.78)"
        ctx:fillRect(6, 6, 236, 48)
        ctx.fillStyle = "#76e088"
        ctx.font = "12px sans-serif"
        ctx:fillText(string.format("Seers Maples (WC %d)", lvl), 14, 24)
        ctx.fillStyle = "#ffffff"
        ctx:fillText(string.format("Yielded: %d logs  XP: %d", sessionYield, sessionXp), 14, 44)
    end,
}
