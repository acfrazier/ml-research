--!nonstrict
manifest {
    apiVersion = 2,
    name = "Player Escort Rendezvous",
    version = "1.0.0",
    author = "274bot",
    description = "Walks to a rendezvous spot, interacts with a named player, and clicks an interface button.",
    category = "Interaction",
    tags = { "player", "follow", "trade", "escort" },
    settings = {
        partner = {
            type = "string",
            default = "bob",
            label = "Partner name",
        },
        action = {
            type = "string",
            default = "Follow",
            options = { "Follow", "Trade with" },
            label = "Player action",
        },
        buttonId = {
            type = "number",
            default = 152,
            min = 1,
            max = 65535,
            label = "Interface button id",
        },
    },
    capabilities = {},
}

local MEET_TILE = { x = 3222, z = 3218, level = 0 }

return {
    tick = function(api: Api)
        local partner = api.settings.str("partner", "bob")
        local action = api.settings.str("action", "Follow")
        local btn = math.floor(api.settings.num("buttonId", 152))

        local w = api.walk.near(MEET_TILE.x, MEET_TILE.z, MEET_TILE.level, 2)
        if w.failed then
            api.stop("could not reach meeting spot")
        end

        api.log("interacting with player", partner, action)
        api.interact.player(partner, action)
        api.wait()

        api.interface.button(btn)
        api.wait()
        api.stop("escort handoff complete")
    end,

    onStop = function(reason: string)
        api.log("escort stopped:", reason)
    end,
}
