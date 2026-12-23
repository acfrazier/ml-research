--!nonstrict
manifest {
    apiVersion = 2,
    name = "Spellbook Teleport Jumper",
    version = "1.0.0",
    author = "274bot",
    description = "Checks walk time via route.inspect and fires a spellbook teleport button when slow.",
    category = "Navigation",
    tags = { "teleport", "interface", "routing" },
    settings = {
        walkTickCap = {
            type = "number",
            default = 10,
            min = 1,
            max = 200,
            label = "Max walk ticks before teleport",
        },
        teleportButton = {
            type = "number",
            default = 1174,
            min = 1,
            max = 65535,
            label = "Spell button component id",
        },
    },
    capabilities = {},
}

local DEST = { x = 2757, z = 3477, level = 0 }

return {
    tick = function(api: Api)
        local x, z, level = api.status.tile()
        if not x or not z or not level then
            api.wait()
            return
        end

        api.route.inspect({ x = x, z = z, level = level }, DEST, {
            allow_teleports = true,
            allow_bank_fetch = true,
        })
        api.wait()

        local plan = api.route.result()
        local cap = api.settings.num("walkTickCap", 10)
        local btn = math.floor(api.settings.num("teleportButton", 1174))

        if plan and plan.ok and plan.ticks > cap then
            api.log("route takes", plan.ticks, "ticks; pressing teleport button", btn)
            api.interface.button(btn)
            api.wait()
        end

        local arrival = api.walk.near(DEST.x, DEST.z, DEST.level, 3, {
            allow_teleports = true,
            allow_bank_fetch = true,
        })
        if not arrival.ok then
            api.stop("final approach failed")
        end
        api.stop("reached Camelot area")
    end,
}
