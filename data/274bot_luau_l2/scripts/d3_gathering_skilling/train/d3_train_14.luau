manifest {
    apiVersion = 2,
    name = "Catherby Shore Fisher",
    version = "1.1",
    author = "HarborOps",
    description = "Fish at Catherby shore with selectable method, bait stocking, and Camelot reserve casts.",
    category = "Gathering",
    tags = { "fishing", "catherby", "teleport" },
    settings = {
        method = {
            type = "string",
            default = "fishing.saltfish.op1",
            options = { "fishing.saltfish.op1", "fishing.cage.lobster" },
            optionLabels = {
                ["fishing.saltfish.op1"] = "Saltwater Net / Bait",
                ["fishing.cage.lobster"] = "Lobster Cage",
            },
            label = "Fishing method",
        },
        baitTarget = { type = "number", default = 400, min = 50, max = 5000, label = "Bait target" },
        reserveCasts = { type = "number", default = 4, min = 1, max = 25, label = "Camelot reserve casts" },
    },
    capabilities = {},
}

local catches = 0
local trips = 0

return {
    tick = function(api: Api)
        if not api.status.inGame() then
            return
        end
        local outcome = api.gather.run({
            skill = "Fishing",
            fishingMethod = api.settings.str("method", "fishing.saltfish.op1"),
            tickMethod = "Off",
            location = "Site",
            site = "fishing.catherby.shore",
            radius = 16,
            disposition = "Bank",
            bank = "Catherby",
            baitTarget = api.settings.num("baitTarget", 400),
            buyTools = true,
            coinTarget = 2500,
            reserveTeleport = "Camelot Teleport",
            reserveCasts = api.settings.num("reserveCasts", 4),
            allowTeleports = true,
            allowWilderness = false,
            allowDangerZones = false,
            deathPolicy = "Recover",
            maxDeaths = 3,
        })
        if outcome.kind == "done" and outcome.value ~= nil and outcome.value.counts ~= nil then
            catches += outcome.value.counts.deposited
            trips += outcome.value.counts.trips
        end
        api.stop(string.format("Catherby done: %d banked in %d trips", catches, trips))
    end,
    onPaint = function(ctx: PaintContext)
        ctx.fillStyle = "rgba(10, 26, 44, 0.8)"
        ctx:fillRect(10, 10, 232, 46)
        ctx.fillStyle = "#66ccff"
        ctx.font = "12px sans-serif"
        ctx:fillText("Catherby Shore Fisher", 18, 28)
        ctx.fillStyle = "#eef6ff"
        ctx:fillText(string.format("Deposited: %d  Trips: %d", catches, trips), 18, 46)
    end,
    onStop = function(reason: string)
        api.log("Catherby Shore Fisher stopped:", reason)
    end,
}
